"""CMG complete script archive.

Every phase script is preserved verbatim (indented under
`if False:` blocks so this file is import-safe). Run the individual
phase*.py files to reproduce experiments.
"""

# ===== phase10_all.py =====
if False:  # archived verbatim: phase10_all.py
    import numpy as np, sys
    from scipy.spatial import cKDTree
    sys.setrecursionlimit(100000)

    def heights_nd(P):
        N=len(P); t=P[:,0].astype(np.float64); X=P[:,1:].astype(np.float64); H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        return H

    def gen_diamond(T,rho,seed,dim):
        # dim = spatial dims (2 for 3D spacetime, 3 for 4D)
        r=np.random.default_rng(seed)
        if dim==3:
            V=np.pi*T**4/24
        else:
            V=np.pi*T**3/12
        Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xyz=(r.random((m,dim))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    class Dinic:
        def __init__(self,n): self.n=n; self.g=[[] for _ in range(n)]
        def add_edge(self,fr,to,cap):
            fwd=[to,cap,None]; rev=[fr,0,fwd]; fwd[2]=rev; self.g[fr].append(fwd); self.g[to].append(rev)
        def bfs(self,s,t):
            self.level=[-1]*self.n; q=[s]; self.level[s]=0
            for v in q:
                for to,cap,rev in self.g[v]:
                    if cap>0 and self.level[to]<0: self.level[to]=self.level[v]+1; q.append(to)
            return self.level[t]>=0
        def dfs(self,v,t,f):
            if v==t: return f
            for i in range(self.it[v],len(self.g[v])):
                self.it[v]=i; e=self.g[v][i]; to,cap,rev=e
                if cap>0 and self.level[v]<self.level[to]:
                    ret=self.dfs(to,t,f if f<cap else cap)
                    if ret: e[1]-=ret; rev[1]+=ret; return ret
            return 0
        def maxflow(self,s,t):
            flow=0
            while self.bfs(s,t):
                self.it=[0]*self.n
                while True:
                    f=self.dfs(s,t,10**9)
                    if not f: break
                    flow+=f
            return flow

    def gf2_rank(cols):
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c^=basis[p]
                else: basis[p]=c; rank+=1; break
        return rank

    def homology_from_U(U):
        M=len(U); parent=list(range(M))
        def find(z):
            while parent[z]!=z:
                parent[z]=parent[parent[z]]; z=parent[z]
            return z
        edges=[]; eidx={}
        for i in range(M):
            for j in range(i+1,M):
                if U[i]&U[j]:
                    eidx[(i,j)]=len(edges); edges.append((i,j)); ri,rj=find(i),find(j)
                    if ri!=rj: parent[rj]=ri
        b0=len(set(find(i) for i in range(M))); E=len(edges)
        if E==M*(M-1)//2: return b0,0,E
        cols=[]
        for i in range(M):
            for j in range(i+1,M):
                if (i,j) not in eidx: continue
                for k in range(j+1,M):
                    if (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
                        cm=0
                        for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
                        cols.append(cm)
        return b0,E-M+b0-gf2_rank(cols),E

    print('=== A. 4D ball-boundary counts at larger T ===')
    for (T,rho,radii) in [(6.0,70.0,[0.8,1.2,1.6,2.0]),(7.0,50.0,[0.8,1.2,1.6,2.0,2.4])]:
        P,N=gen_diamond(T,rho,8400+int(T*10),3); H=heights_nd(P); ell=rho**-0.25
        nl=int(H.max())+1; kmid=nl//2
        subset=np.where(np.abs(H-kmid)<=1)[0]; coords=P[subset,1:]; layers=H[subset]; M=len(subset)
        edges=set()
        for lev in [kmid-1,kmid,kmid+1]:
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            tree=cKDTree(coords[idxs]); _,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
            for ii,row in enumerate(ind):
                for jj in row:
                    a,b=int(idxs[ii]),int(idxs[jj])
                    if a!=b: edges.add((min(a,b),max(a,b)))
        for lev in [kmid-1,kmid]:
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
            treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
            for ii,p in enumerate(A): q=int(B[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
            treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
            for ii,p in enumerate(B): q=int(A[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
        edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
        print(f' T={T} rho={rho} N={N} hmax={nl} subset={M} edges={len(edges)} ell={ell:.3f}')
        cs=[]
        for rb in radii:
            inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b]); cs.append(c)
            print(f'  r={rb}: crossing={c} coeff={c/((4*np.pi*rb*rb)/ell**2):.3f}')
        rs=np.array(radii); cs=np.array(cs,float)
        print(f'  slope logcount vs logr = {np.polyfit(np.log(rs),np.log(cs),1)[0]:.3f}')
        if T==6.0:
            rb=1.2; inside=rad<=rb; S=M; TT=M+1; din=Dinic(M+2); INF=M+5
            for a,b in edges: din.add_edge(a,b,1); din.add_edge(b,a,1)
            for a in np.where(inside)[0]: din.add_edge(S,int(a),INF)
            for a in np.where(~inside)[0]: din.add_edge(int(a),TT,INF)
            print(f'  Dinic spot-check T=6 r=1.2: mincut={din.maxflow(S,TT)} (crossing={cs[len(radii)//2-1] if False else "see above"})')

    print('\n=== B. 3D thickened-antichain homology ===')
    for seed in [8501,8502]:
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
        A=np.array(A); print(f' seed={seed} N={N} antichain={len(A)}')
        # comparability to each a (vectorized rows)
        compA=[]
        for a in A:
            dt=np.abs(t-t[a]); dd=np.sqrt(np.sum((X-X[a])**2,axis=1)); compA.append(dt>=dd)
        compA=np.array(compA)
        distA=np.full(N,10**9)
        for ai,a in enumerate(A):
            d=np.abs(H-H[a]); m=compA[ai]; distA[m]=np.minimum(distA[m],d[m])
        out=[]
        for rr in [0,1,2,4,8,16]:
            thick=np.where(distA<=rr)[0]; pos={int(p):i for i,p in enumerate(thick)}; U=[]
            for ai in range(len(A)):
                mask=0
                for p in thick:
                    if compA[ai,p]: mask|=(1<<pos[int(p)])
                U.append(mask)
            b0,b1,E=homology_from_U(U); out.append((rr,b0,b1,E))
        print(f'  detail={out}')

# ===== phase10_fix3d.py =====
if False:  # archived verbatim: phase10_fix3d.py
    import numpy as np, sys
    sys.setrecursionlimit(100000)
    from pathlib import Path as _P; exec(open(_P(__file__).with_name('phase10_all.py')).read().split("print('=== A.")[0].split("print('=== B.")[0])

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

# ===== phase11_all.py =====
if False:  # archived verbatim: phase11_all.py
    import numpy as np, itertools, sys
    from scipy.spatial import cKDTree
    sys.setrecursionlimit(100000)

    def gf2_rank(cols):
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c^=basis[p]
                else: basis[p]=c; rank+=1; break
        return rank

    def betti_from_U(U):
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
        if E==M*(M-1)//2: return b0,0,0,E,0,0
        tris=[]; tidx={}
        for t in itertools.combinations(range(M),3):
            if U[t[0]]&U[t[1]]&U[t[2]]:
                tidx[t]=len(tris); tris.append(t)
        cols2=[]
        for (i,j,k) in tris:
            cm=0
            for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
            cols2.append(cm)
        r2=gf2_rank(cols2); b1=E-M+b0-r2
        cols3=[]
        for tet in itertools.combinations(range(M),4):
            if U[tet[0]]&U[tet[1]]&U[tet[2]]&U[tet[3]]:
                cm=0
                for face in itertools.combinations(tet,3):
                    if face in tidx: cm|=(1<<tidx[face])
                cols3.append(cm)
        r3=gf2_rank(cols3); b2=(len(tris)-r2)-r3
        return b0,b1,b2,E,len(tris),len(cols3)

    print('=== A. Periodic T^2 slice homology (3D spacetime, spatial torus) ===')
    for seed in [555,556]:
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=50.0; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        dt=t[:,None]-t[None,:]
        dx=np.abs(x[:,None]-x[None,:]); dx=np.minimum(dx,C-dx)
        dy=np.abs(y[:,None]-y[None,:]); dy=np.minimum(dy,C-dy)
        LE=(dt>=0)&(dt*dt>=dx*dx+dy*dy)
        band=np.where(np.abs(t-Tt/2)<0.2)[0]
        pick=r.choice(band,size=min(36,len(band)),replace=False); A=np.sort(pick); M=len(A)
        past=[]
        for a in A:
            mask=0
            for j in np.where(LE[a])[0]: mask|=(1<<int(j))
            past.append(mask)
        D=np.zeros((M,M),dtype=int)
        for i in range(M):
            for j in range(M): D[i,j]=(past[i]^past[j]).bit_count()
        np.fill_diagonal(D,10**9); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
        print(f' seed={seed} N={N} sample={M} median_nn_symdiff={d1}')
        for f in [1.2,1.8,2.6,3.6,5.0,8.0]:
            Rad=f*d1; U=[]
            for i in range(M):
                mask=0
                for j in range(M):
                    if D[i,j]<=Rad: mask|=(1<<j)
                U.append(mask)
            b0,b1,b2,E,ntr,ntet=betti_from_U(U)
            print(f'  R/d1={f:.1f}: b0={b0} b1={b1} b2={b2} E={E} tris={ntr} tets={ntet}')

    print('\n=== B. 4D ball counts with thicker mid-slab (T=7) ===')
    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def heights_nd(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        return H

    T=7.0; rho=50.0; P,N=gen4(T,rho,8407); H=heights_nd(P); ell=rho**-0.25
    nl=int(H.max())+1; kmid=nl//2
    for halfwidth in [1,3]:
        subset=np.where(np.abs(H-kmid)<=halfwidth)[0]; coords=P[subset,1:]; layers=H[subset]
        edges=set(); levs=range(kmid-halfwidth,kmid+halfwidth+1)
        for lev in levs:
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            tree=cKDTree(coords[idxs]); _,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
            for ii,row in enumerate(ind):
                for jj in row:
                    a,b=int(idxs[ii]),int(idxs[jj])
                    if a!=b: edges.add((min(a,b),max(a,b)))
        for lev in range(kmid-halfwidth,kmid+halfwidth):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
            treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
            for ii,p in enumerate(A): q=int(B[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
            treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
            for ii,p in enumerate(B): q=int(A[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
        edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
        print(f' halfwidth={halfwidth} subset={len(subset)} edges={len(edges)}')
        for rb in [0.8,1.2,1.6,2.0,2.4]:
            inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
            print(f'  r={rb}: crossing={c} coeff={c/((4*np.pi*rb*rb)/ell**2):.3f}')

# ===== phase11_torus2.py =====
if False:  # archived verbatim: phase11_torus2.py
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

# ===== phase12_ripser.py =====
if False:  # archived verbatim: phase12_ripser.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    from ripser import ripser

    seed=555; r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
        m=(t[i]-t[:i])**2>=dx*dx+dy*dy
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2
    subset=np.where(np.abs(H-kmid)<=2)[0]
    coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; Msub=len(subset)
    print(f'N={N} slab={Msub}')
    dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
    dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
    Dsp=np.sqrt(dx*dx+dy*dy)
    # stacked graph distances
    rows=[]; cols=[]; data=[]
    for lev in range(kmid-2,kmid+3):
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
        for ii,a in enumerate(idxs):
            for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
    for lev in range(kmid-2,kmid+2):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
        for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    G=sp.csr_matrix((data,(rows,cols)),shape=(Msub,Msub)); G=G.maximum(G.T)
    Dg=dijkstra(G,directed=False)
    print(f'graph dist finite frac={np.mean(np.isfinite(Dg)):.3f} max={np.max(Dg[np.isfinite(Dg)]):.3f}')

    for name,D in [('spatial torus dist',Dsp),('stacked graph dist',Dg)]:
        res=ripser(D,distance_matrix=True,maxdim=2,thresh=1.5)
        dgms=res['dgms']
        print(f'\n{name}:')
        for dim in range(3):
            bars=dgms[dim]
            if len(bars)==0: print(f' dim{dim}: none'); continue
            finite=bars[np.isfinite(bars[:,1])]; pers=finite[:,1]-finite[:,0]
            order=np.argsort(pers)[::-1]
            print(f' dim{dim}: longest bars (birth,death,pers):')
            for oo in order[:6]: print(f'   {finite[oo,0]:.3f} {finite[oo,1]:.3f} {pers[oo]:.3f}')

# ===== phase12_torus2.py =====
if False:  # archived verbatim: phase12_torus2.py
    import numpy as np, itertools
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    def gf2_rank(cols):
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c^=basis[p]
                else: basis[p]=c; rank+=1; break
        return rank

    def betti01(U):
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

    seed=555; r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
        m=(t[i]-t[:i])**2>=dx*dx+dy*dy
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2
    subset=np.where(np.abs(H-kmid)<=2)[0]
    print(f'N={N} hmax={H.max()} slab points={len(subset)}')
    coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; Msub=len(subset)
    # pairwise torus spatial distances within subset (<=~400 pts fine)
    dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
    dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
    Dsp=np.sqrt(dx*dx+dy*dy)
    rows=[]; cols=[]; data=[]
    # spatial kNN within same layer
    for lev in range(kmid-2,kmid+3):
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
        for ii,a in enumerate(idxs):
            for jj in np.argsort(sub[ii])[:6]:
                b=int(idxs[jj]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    # temporal nearest between consecutive layers (by spatial dist)
    for lev in range(kmid-2,kmid+2):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
        sub=Dsp[np.ix_(A,B)]
        for ii,a in enumerate(A):
            b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        for jj,b in enumerate(B):
            a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    G=sp.csr_matrix((data,(rows,cols)),shape=(Msub,Msub)); G=G.maximum(G.T)
    Dg=dijkstra(G,directed=False)
    # sample 120 slab points
    samp=np.sort(r.choice(Msub,size=min(120,Msub),replace=False)); M=len(samp)
    D=Dg[np.ix_(samp,samp)]
    print(f'sample M={M} finite={np.mean(np.isfinite(D)):.3f}')
    np.fill_diagonal(D,np.inf); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
    print(f'median NN graph distance={d1:.3f}')
    for f in [1.3,1.7,2.1,2.6,3.2,4.0]:
        Rad=f*d1; U=[]
        for i in range(M):
            mask=0
            for j in range(M):
                if D[i,j]<=Rad: mask|=(1<<j)
            U.append(mask)
        b0,b1,E,ntr=betti01(U)
        print(f' R/d1={f}: b0={b0} b1={b1} E={E} tris={ntr}')

# ===== phase12_torus_graph.py =====
if False:  # archived verbatim: phase12_torus_graph.py
    import numpy as np, itertools
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    def gf2_rank(cols):
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c^=basis[p]
                else: basis[p]=c; rank+=1; break
        return rank

    def betti01(U):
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
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        # heights DP
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2 >= dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        kmid=int(H.max())//2
        mid=np.where(H==kmid)[0]
        # sample at most 80 from mid layer (evenly by x+y sort)
        if len(mid)>80:
            pick=np.linspace(0,len(mid)-1,80).round().astype(int); mid=mid[sorted(set(pick))]
        M=len(mid); X=x[mid]; Y=y[mid]
        # pairwise torus spatial distances
        dx=np.abs(X[:,None]-X[None,:]); dx=np.minimum(dx,C-dx)
        dy=np.abs(Y[:,None]-Y[None,:]); dy=np.minimum(dy,C-dy)
        Dsp=np.sqrt(dx*dx+dy*dy)
        # kNN graph k=6, weights=spatial dist
        rows=[]; cols=[]; data=[]
        Dtmp=Dsp.copy(); np.fill_diagonal(Dtmp,np.inf)
        for i in range(M):
            nn=np.argsort(Dtmp[i])[:6]
            for j in nn:
                rows.append(i); cols.append(int(j)); data.append(Dsp[i,j])
        G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
        Dg=dijkstra(G,directed=False)
        if not np.all(np.isfinite(Dg)):
            print(f'seed={seed}: mid layer graph disconnected, finite frac={np.mean(np.isfinite(Dg)):.2f}'); continue
        np.fill_diagonal(Dg,10**9); d1=np.median(np.min(Dg,axis=1)); np.fill_diagonal(Dg,0)
        print(f'seed={seed} N={N} hmax={H.max()} midlayer_M={M} median_nn_graphdist={d1:.3f}')
        for f in [1.2,1.6,2.0,2.4,2.8,3.4,4.2]:
            Rad=f*d1; U=[]
            for i in range(M):
                mask=0
                for j in range(M):
                    if Dg[i,j]<=Rad: mask|=(1<<j)
                U.append(mask)
            b0,b1,E,ntr=betti01(U)
            print(f'  R/d1={f:.1f}: b0={b0} b1={b1} E={E} tris={ntr}')

# ===== phase13_torus.py =====
if False:  # archived verbatim: phase13_torus.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    from ripser import ripser

    def run_config(seed,rho,hw,k,sample_max=520):
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2>=dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        kmid=int(H.max())//2
        subset=np.where(np.abs(H-kmid)<=hw)[0]
        coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; Msub=len(subset)
        dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
        dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
        Dsp=np.sqrt(dx*dx+dy*dy)
        rows=[]; cols=[]; data=[]
        for lev in range(kmid-hw,kmid+hw+1):
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
            kk=min(k,len(idxs)-1)
            for ii,a in enumerate(idxs):
                for b in idxs[np.argsort(sub[ii])[:kk]]:
                    rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
        for lev in range(kmid-hw,kmid+hw):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
            sub=Dsp[np.ix_(A,B)]
            for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
            for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        G=sp.csr_matrix((data,(rows,cols)),shape=(Msub,Msub)); G=G.maximum(G.T)
        Dg=dijkstra(G,directed=False)
        if Msub>sample_max:
            pick=np.sort(r.choice(Msub,size=sample_max,replace=False)); Duse=Dg[np.ix_(pick,pick)]
        else:
            Duse=Dg
        print(f' rho={rho} hw={hw} k={k}: N={N} slab={Msub} used={Duse.shape[0]} finite={np.mean(np.isfinite(Duse)):.3f}')
        res=ripser(Duse,distance_matrix=True,maxdim=2,thresh=1.3)
        for dim in [1,2]:
            bars=res['dgms'][dim]
            fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
            top=[round(float(pers[i]),3) for i in o[:4]]
            gap=(pers[o[1]]/pers[o[2]]) if dim==1 and len(o)>2 else (pers[o[0]]/pers[o[1]] if len(o)>1 else np.nan)
            print(f'  dim{dim} top persistences={top} gap_ratio={gap:.2f}')

    for cfg in [(60.0,2,6),(60.0,3,10),(120.0,2,10)]:
        run_config(555,*cfg)

# ===== phase14_stars.py =====
if False:  # archived verbatim: phase14_stars.py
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

# ===== phase15_persist.py =====
if False:  # archived verbatim: phase15_persist.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    from ripser import ripser

    def run(seed,keep):
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        mask=r.random(N)<keep; t=t[mask]; x=x[mask]; y=y[mask]; N=int(mask.sum())
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2>=dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        kmid=int(H.max())//2
        subset=np.where(np.abs(H-kmid)<=2)[0]
        coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
        dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
        dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
        Dsp=np.sqrt(dx*dx+dy*dy)
        rows=[]; cols=[]; data=[]
        for lev in range(kmid-2,kmid+3):
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
            for ii,a in enumerate(idxs):
                for b in idxs[np.argsort(sub[ii])[:6]]:
                    rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
        for lev in range(kmid-2,kmid+2):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
            for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
            for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
        Dg=dijkstra(G,directed=False)
        finite=np.mean(np.isfinite(Dg))
        res=ripser(Dg,distance_matrix=True,maxdim=2,thresh=1.3)
        out={}
        for dim in [1,2]:
            bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
            out[dim]=[round(float(pers[i]),3) for i in o[:4]]
        print(f'keep={keep}: N={N} slab={M} finite={finite:.3f} H1={out[1]} H2={out[2]}')

    for keep in [1.0,0.5,0.25,0.125]:
        run(555,keep)

# ===== phase16_persist_dense.py =====
if False:  # archived verbatim: phase16_persist_dense.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    from ripser import ripser

    def run(seed,keep,rho=120.0,k=10,hw=2):
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        mask=r.random(N)<keep; t=t[mask]; x=x[mask]; y=y[mask]; N=int(mask.sum())
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2>=dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        kmid=int(H.max())//2
        subset=np.where(np.abs(H-kmid)<=hw)[0]
        coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
        dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
        dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
        Dsp=np.sqrt(dx*dx+dy*dy)
        rows=[]; cols=[]; data=[]
        for lev in range(kmid-hw,kmid+hw+1):
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
            kk=min(k,len(idxs)-1)
            for ii,a in enumerate(idxs):
                for b in idxs[np.argsort(sub[ii])[:kk]]:
                    rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
        for lev in range(kmid-hw,kmid+hw):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
            for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
            for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
        Dg=dijkstra(G,directed=False)
        res=ripser(Dg,distance_matrix=True,maxdim=2,thresh=1.3)
        out={}
        for dim in [1,2]:
            bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
            out[dim]=[round(float(pers[i]),3) for i in o[:4]]
        print(f'keep={keep}: N={N} slab={M} H1={out[1]} H2={out[2]}')

    for keep in [1.0,0.5,0.25]:
        run(555,keep)

# ===== phase17_all.py =====
if False:  # archived verbatim: phase17_all.py
    import numpy as np
    from scipy.spatial import cKDTree

    print('=== A. Kernel velocity convergence vs L (XX chain) ===')
    N=1000
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    for L in [40,80,120,240]:
        start=(N-L)//2; A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.T
        R=L/2; j0=L//2; v=0.0
        for d in range(1,L,2):
            if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
            if j0-d>=0: v += -2*d*K[j0,j0-d]*np.sin(d*np.pi/2) if False else 0.0
        # note: centre-row sum over +d only as before (symmetric kernel gives same by symmetry of dispersion formula)
        print(f' L={L} R={R:.0f} v_kernel={v:.2f} piR={np.pi*R:.2f} ratio={v/(np.pi*R):.3f}')

    print('\n=== B. 4D ball coefficient vs slab half-width (T=6) ===')
    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def heights_nd(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        return H

    T=6.0; rho=70.0; P,N=gen4(T,rho,8406); H=heights_nd(P); ell=rho**-0.25
    nl=int(H.max())+1; kmid=nl//2
    print(f' N={N} hmax={nl} ell={ell:.3f}')
    for hw in [0,1,2]:
        subset=np.where(np.abs(H-kmid)<=hw)[0]; coords=P[subset,1:]; layers=H[subset]
        edges=set()
        for lev in range(kmid-hw,kmid+hw+1):
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            tree=cKDTree(coords[idxs]); _,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
            for ii,row in enumerate(ind):
                for jj in row:
                    a,b=int(idxs[ii]),int(idxs[jj])
                    if a!=b: edges.add((min(a,b),max(a,b)))
        for lev in range(kmid-hw,kmid+hw):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
            treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
            for ii,p in enumerate(A): q=int(B[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
            treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
            for ii,p in enumerate(B): q=int(A[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
        edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
        coeffs=[]
        for rb in [0.8,1.2,1.6,2.0]:
            inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
            coeffs.append(c/((4*np.pi*rb*rb)/ell**2))
        print(f' hw={hw} (layers={2*hw+1}) subset={len(subset)} edges={len(edges)} coeffs={[round(c,3) for c in coeffs]} mean={np.mean(coeffs):.3f} per_layer={np.mean(coeffs)/(2*hw+1):.3f}')

# ===== phase18_all.py =====
if False:  # archived verbatim: phase18_all.py
    import numpy as np
    from scipy.spatial import cKDTree

    print('=== A. 4D ball coefficient: seeds x kNN x half-width ===')
    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def heights_nd(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        return H

    T=6.0; rho=70.0; ell=rho**-0.25; radii=[0.8,1.2,1.6,2.0]
    results={}
    for seed in [8406,8407,8408]:
        P,N=gen4(T,rho,seed); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
        for hw in [0,1]:
            subset=np.where(np.abs(H-kmid)<=hw)[0]; coords=P[subset,1:]; layers=H[subset]; rad=np.linalg.norm(coords,axis=1)
            # temporal edges (independent of k)
            tedges=set()
            if hw==1:
                for lev in [kmid-1,kmid]:
                    A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
                    treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
                    for ii,p in enumerate(A): q=int(B[nn[ii]]); tedges.add((min(int(p),q),max(int(p),q)))
                    treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
                    for jj,p in enumerate(B): q=int(A[nn[jj]]); tedges.add((min(int(p),q),max(int(p),q)))
            for k in [4,6,10]:
                edges=set(tedges)
                for lev in range(kmid-hw,kmid+hw+1):
                    idxs=np.where(layers==lev)[0]
                    if len(idxs)<2: continue
                    tree=cKDTree(coords[idxs]); _,ind=tree.query(coords[idxs],k=min(k+1,len(idxs)))
                    for ii,row in enumerate(ind):
                        for jj in row:
                            a,b=int(idxs[ii]),int(idxs[jj])
                            if a!=b: edges.add((min(a,b),max(a,b)))
                coeffs=[]
                for rb in radii:
                    inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
                    coeffs.append(c/((4*np.pi*rb*rb)/ell**2))
                results.setdefault((hw,k),[]).extend(coeffs)
                print(f' seed={seed} hw={hw} k={k}: mean_coeff={np.mean(coeffs):.3f} coeffs={[round(c,2) for c in coeffs]}')
    print(' summary (mean over seeds x radii):')
    for key in sorted(results):
        v=np.array(results[key]); print(f'  hw={key[0]} k={key[1]}: {v.mean():.3f} +- {v.std(ddof=1):.3f} (n={len(v)})')

    print('\n=== B. Kernel velocity vs total N at fixed L=240 ===')
    L=240; R=L/2
    for N in [1000,2000,3000]:
        H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
        ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
        start=(N-L)//2; A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.T
        j0=L//2; v=0.0
        for d in range(1,L,2):
            if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
        print(f' N={N} L=240: v_kernel={v:.2f} piR={np.pi*R:.2f} ratio={v/(np.pi*R):.3f}')

# ===== phase19_links.py =====
if False:  # archived verbatim: phase19_links.py
    import numpy as np
    from scipy.spatial import cKDTree

    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def heights_nd(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        return H

    T=6.0; rho=70.0; ell=rho**-0.25
    for seed in [8406,8407]:
        P,N=gen4(T,rho,seed); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
        t=P[:,0]; X=P[:,1:]
        # height-1 comparable links between consecutive layers in slab kmid-1..kmid+1 (interfaces kmid-1->kmid, kmid->kmid+1)
        edges=[]
        for lev in [kmid-1,kmid]:
            A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
            treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=3*ell)
            for ii,p in enumerate(A):
                for jj in pairs[ii]:
                    q=B[jj]
                    if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2):
                        edges.append((int(p),int(q)))
        rad=np.linalg.norm(X,axis=1)
        print(f'seed={seed} N={N} hmax={nl} slab_interfaces=2 height1_links={len(edges)} ell={ell:.3f}')
        for rb in [0.8,1.2,1.6,2.0]:
            inside=rad<=rb
            c=sum(1 for a,b in edges if inside[a]!=inside[b])
            area=4*np.pi*rb*rb
            print(f'  r={rb}: boundary_height1_links={c} coeff_vs_area/ell2={c/(area/ell**2):.3f} per_interface={c/(area/ell**2)/2:.3f}')

# ===== phase1_2d.py =====
if False:  # archived verbatim: phase1_2d.py
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph
    from scipy.linalg import eigvalsh

    rng_global = np.random.default_rng(20261211)

    class BITMax:
        def __init__(self,n): self.n=n; self.a=[0]*n
        def update(self,i,val):
            i+=1
            while i<=self.n:
                if val>self.a[i-1]: self.a[i-1]=val
                i+=i&-i
        def query(self,i): # max over [0..i], i may -1
            if i<0: return 0
            i+=1; r=0
            while i>0:
                r=max(r,self.a[i-1]); i-=i&-i
            return r

    class BITSum:
        def __init__(self,n): self.n=n; self.a=[0]*(n+1)
        def add(self,i,v):
            i+=1
            while i<=self.n:
                self.a[i]+=v; i+=i&-i
        def sum(self,i):
            if i<0: return 0
            i+=1; r=0
            while i>0:
                r+=self.a[i]; i-=i&-i
            return r

    def longest_chain(v_sorted_by_u):
        # compress v
        comp={val:i for i,val in enumerate(np.unique(v_sorted_by_u))}
        bit=BITMax(len(comp)); best=0
        for v in v_sorted_by_u:
            idx=comp[v]; cur=bit.query(idx)+1; best=max(best,cur); bit.update(idx,cur)
        return best

    def comparable_pairs(u,v):
        # sort by u descending, count previous (larger u) with v>= current v
        order=np.argsort(-u); vs=v[order]
        comp={val:i for i,val in enumerate(np.unique(v))}
        bit=BITSum(len(comp)); total=0; inserted=0
        for vv in vs:
            idx=comp[vv]
            total += inserted - bit.sum(idx-1)
            bit.add(idx,1); inserted+=1
        return total

    def gen(L,rho,seed):
        r=np.random.default_rng(seed)
        N=r.poisson(rho*L*L)
        pts=r.random((N,2))*L  # u,v in [0,L]^2
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]
        return pts[:,0],pts[:,1],N

    def cover_crossing_count(u,v,L):
        s=u+v; N=len(u); cnt=0; total_links=0
        for i in range(N):
            fut=v[i+1:]
            if len(fut)==0: continue
            mask=fut>v[i]
            vals=np.where(mask,fut,np.inf)
            cum=np.minimum.accumulate(vals)
            prevmin=np.empty_like(cum); prevmin[0]=np.inf; prevmin[1:]=cum[:-1]
            cmask=mask & (fut<prevmin)
            js=np.where(cmask)[0]+i+1
            total_links+=len(js)
            cnt+=int(np.sum((s[i]<L)&(s[js]>=L)))
        return cnt,total_links

    def slice_analysis(u,v,L,rho,seed):
        s=u+v; x=(u-v)/2
        w=0.18
        m=np.abs(s-L)<w
        xs=np.sort(x[m]); M=len(xs)
        if M<10: return None
        # path graph consecutive in x
        A=np.zeros((M,M))
        for i in range(M-1): A[i,i+1]=A[i+1,i]=1.0
        deg=A.sum(axis=1); Dm12=np.diag(1/np.sqrt(deg))
        Lsym=np.eye(M)-Dm12@A@Dm12
        evals=eigvalsh(Lsym)
        ts=np.logspace(0,3,25)
        pt=np.array([np.mean(np.exp(-t*evals)) for t in ts])
        # fit slope where pt in [0.25,0.02]
        sel=(pt<0.25)&(pt>0.02)
        if np.sum(sel)>=3:
            slope=np.polyfit(np.log(ts[sel]),np.log(pt[sel]),1)[0]
        else: slope=np.nan
        # homology of clique complex on line points vs radius
        gaps=np.diff(xs); dxmed=np.median(gaps)
        hom=[]
        for rf in [0.75,1,1.5,2,3,4,6,9]:
            r=rf*dxmed
            parent=list(range(M))
            def find(a):
                while parent[a]!=a:
                    parent[a]=parent[parent[a]]; a=parent[a]
                return a
            def union(a,b):
                ra,rb=find(a),find(b)
                if ra!=rb: parent[rb]=ra
            edges=[]
            for i in range(M):
                j=i+1
                while j<M and xs[j]-xs[i]<=r:
                    edges.append((i,j)); union(i,j); j+=1
            b0=len(set(find(i) for i in range(M)))
            eidx={e:k for k,e in enumerate(edges)}
            cols=[]
            for i in range(M):
                # triangles i<j<k with xk-xi<=r
                js=[j for j in range(i+1,M) if xs[j]-xs[i]<=r]
                for jj in js:
                    for kk in range(jj+1,M):
                        if xs[kk]-xs[i]<=r:
                            mask=0
                            for e in [(jj,kk),(i,kk),(i,jj)]: mask |= (1<<eidx[e])
                            cols.append(mask)
            # rank over GF(2), columns as bit ints over edge rows
            basis={}; rank=0
            for c0 in cols:
                c=c0
                while c:
                    p=c.bit_length()-1
                    if p in basis: c ^= basis[p]
                    else: basis[p]=c; rank+=1; break
            E=len(edges); b1=E-M+b0-rank
            hom.append((rf,b0,b1,E))
        return dict(M=M,dxmed=float(dxmed),slope=float(slope),hom=hom,pt_range=(float(pt.min()),float(pt.max())))

    def full_graph_spectral_dimension(u,v,rho,kappa=4.0,R=40,tmax=60,seed=1):
        N=len(u); rows=[]; cols=[]
        thresh=kappa/rho
        for i in range(N):
            js=np.arange(i+1,N)
            du=u[js]-u[i]; dv=v[js]-v[i]
            m=(dv>=0)&(du*dv<=thresh)
            jj=js[m]
            rows.extend([i]*len(jj)); cols.extend(jj.tolist())
        rows=np.array(rows); cols=np.array(cols)
        A=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N)); A=A+A.T
        A.data[:]=1.0
        ncomp,labels=csgraph.connected_components(A,directed=False)
        deg=np.asarray(A.sum(axis=1)).ravel(); deg[deg==0]=1
        Dm12=sp.diags(1/np.sqrt(deg))
        S=Dm12@A@Dm12
        # lazy walk operator P=(I+S)/2; Hutchinson trace estimate
        r=np.random.default_rng(seed)
        Z=r.choice([-1.0,1.0],size=(N,R))
        V=Z.copy(); traces=[]
        # apply S: Dm12 A Dm12
        for step in range(1,tmax+1):
            SV=Dm12@(A@(Dm12@V))
            V=(V+SV)/2
            if step in [1,2,3,4,5,7,10,14,20,28,40,50,60]:
                tr=np.mean(np.sum(Z*V,axis=0))
                traces.append((step,tr/N))
        steps=np.array([a for a,b in traces],float); pt=np.array([b for a,b in traces])
        sel=(steps>=5)&(steps<=40)&(pt>0)
        slope=np.polyfit(np.log(steps[sel]),np.log(pt[sel]),1)[0] if np.sum(sel)>=3 else np.nan
        return dict(edges=A.nnz//2,avgdeg=float(A.nnz/N),ncomp=int(ncomp),dspec=float(-2*slope),steps=steps,pt=pt,traces=traces)

    print('=== 2D Phase 1: CMG (Causal Modular Geometry) ===')
    rho=120.0; ell0=1/np.sqrt(rho)
    Ls=[2.0,2.5,3.0,3.5,4.0,5.0]
    rows=[]
    for idx,L in enumerate(Ls):
        u,v,N=gen(L,rho,100+idx)
        Lc=longest_chain(v)
        comp=comparable_pairs(u,v); tot=N*(N-1)/2; frac=comp/tot if tot else np.nan
        cnt,links=cover_crossing_count(u,v,L)
        rows.append((L,N,Lc,frac,cnt,links))
        print(f'L={L:.1f} N={N} longest={Lc} L/sqrt(N)={Lc/np.sqrt(N):.3f} comparable_frac={frac:.4f} cover_links={links} crossing_midline={cnt} cross/(L/ell0)={cnt/(L/ell0):.3f}')
        if L in [3.0,4.0]:
            sa=slice_analysis(u,v,L,rho,200+idx)
            print(f'  slice: M={sa["M"]} dxmed={sa["dxmed"]:.4f} heat_slope={sa["slope"]:.3f} -> spatial_dim={-2*sa["slope"]:.3f}')
            print('  slice homology (r/dxmed,b0,b1,E):',sa['hom'])
            fg=full_graph_spectral_dimension(u,v,rho,kappa=4.0,seed=300+idx)
            print(f'  full local graph: edges={fg["edges"]} avgdeg={fg["avgdeg"]:.2f} components={fg["ncomp"]} spectral_dim={fg["dspec"]:.3f}')
            print('   return probs:',[(int(s),round(float(p),5)) for s,p in fg['traces']])

    Ls_arr=np.array([r[0] for r in rows]); Ns=np.array([r[1] for r in rows],float); Lcs=np.array([r[2] for r in rows],float); cnts=np.array([r[4] for r in rows],float)
    slope_chain=np.polyfit(np.log(Ns),np.log(Lcs),1)[0]
    slope_cross=np.polyfit(np.log(Ls_arr),np.log(cnts),1)[0]
    print(f'FIT longest chain: logL vs logN slope={slope_chain:.3f} -> d_chain={1/slope_chain:.3f}')
    print(f'FIT crossing links: logC vs logL slope={slope_cross:.3f} (1=length law, 2=area/volume law in 2D)')
    print(f'comparable fraction mean={np.mean([r[3] for r in rows]):.4f} (square uv interval expectation 0.5)')

# ===== phase1_all.py =====
if False:  # archived verbatim: phase1_all.py
    import numpy as np, sys, time
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph
    sys.setrecursionlimit(100000)

    # ---------- utilities ----------
    class BITMax:
        def __init__(self,n): self.n=n; self.a=[0]*(n+1)
        def query(self,i):
            if i<0: return 0
            i+=1; r=0
            while i>0:
                if self.a[i]>r: r=self.a[i]
                i-=i&-i
            return r
        def update(self,i,val):
            i+=1
            while i<=self.n:
                if val>self.a[i]: self.a[i]=val
                i+=i&-i

    def gen2(L,rho,seed):
        r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]
        return pts[:,0].copy(),pts[:,1].copy(),N

    def heights_longest(u,v):
        # u,v sorted by u asc (then v asc); returns height (longest chain ending at p) and max
        comp={val:i for i,val in enumerate(np.unique(v))}
        bit=BITMax(len(comp)); h=np.empty(len(u),dtype=int)
        # process groups of equal u together (none expected, but be safe)
        i=0; N=len(u)
        while i<N:
            j=i
            while j<N and u[j]==u[i]: j+=1
            vals=[]
            for k in range(i,j):
                cur=bit.query(comp[v[k]])+1; h[k]=cur; vals.append((comp[v[k]],cur))
            for idx,val in vals: bit.update(idx,val)
            i=j
        return h,int(h.max()) if N else 0

    def cover_edges(u,v):
        N=len(u); edges=[]
        for i in range(N):
            fut=v[i+1:]
            if len(fut)==0: continue
            mask=fut>v[i]
            vals=np.where(mask,fut,np.inf)
            cum=np.minimum.accumulate(vals)
            prevmin=np.empty_like(cum); prevmin[0]=np.inf; prevmin[1:]=cum[:-1]
            js=np.where(mask & (fut<prevmin))[0]+i+1
            for j in js: edges.append((i,int(j)))
        return edges

    # ---------- Dinic (optimized enough) ----------
    class Dinic:
        def __init__(self,n):
            self.n=n; self.g=[[] for _ in range(n)]; self.level=[0]*n; self.it=[0]*n
        def add_edge(self,fr,to,cap):
            fwd=[to,cap,None]; rev=[fr,0,fwd]; fwd[2]=rev
            self.g[fr].append(fwd); self.g[to].append(rev)
        def bfs(self,s,t):
            self.level=[-1]*self.n; q=[s]; self.level[s]=0
            for v in q:
                for to,cap,rev in self.g[v]:
                    if cap>0 and self.level[to]<0:
                        self.level[to]=self.level[v]+1; q.append(to)
            return self.level[t]>=0
        def dfs(self,v,t,f):
            if v==t: return f
            for i in range(self.it[v],len(self.g[v])):
                self.it[v]=i; e=self.g[v][i]; to,cap,rev=e
                if cap>0 and self.level[v]<self.level[to]:
                    ret=self.dfs(to,t,f if f<cap else cap)
                    if ret:
                        e[1]-=ret; rev[1]+=ret; return ret
            return 0
        def maxflow(self,s,t):
            flow=0; INF=10**9
            while self.bfs(s,t):
                self.it=[0]*self.n
                while True:
                    f=self.dfs(s,t,INF)
                    if not f: break
                    flow+=f
            return flow

    def mincut_once(L,rho,seed):
        u,v,N=gen2(L,rho,seed); edges=cover_edges(u,v)
        indeg=np.zeros(N,int); outdeg=np.zeros(N,int)
        for a,b in edges: outdeg[a]+=1; indeg[b]+=1
        S=N; T=N+1; din=Dinic(N+2); INF=N+5
        for a,b in edges: din.add_edge(a,b,1)
        for a in np.where(indeg==0)[0]: din.add_edge(S,int(a),INF)
        for a in np.where(outdeg==0)[0]: din.add_edge(int(a),T,INF)
        return din.maxflow(S,T),N,len(edges)

    print('=== STEP 1: multi-seed directed min-cut scaling (2D) ===')
    rho=120.0; ell0=1/np.sqrt(rho)
    for L in [2.0,3.0,4.0,5.0]:
        vals=[]
        for si in range(4):
            seed=7000+int(L*10)*100+si
            val,N,E=mincut_once(L,rho,seed); vals.append(val)
            print(f' L={L} seed={seed} N={N} E={E} mincut={val}')
        vals=np.array(vals,float)
        print(f' -> L={L}: mean_cut={vals.mean():.2f} +- {vals.std(ddof=1):.2f}; mean/(L/ell0)={vals.mean()/(L/ell0):.3f}')

    # ---------- Step 2: stacked-slice D ----------
    print('\n=== STEP 2: stacked-slice D (height layers) ===')
    for L,seed in [(3.0,310),(4.0,410)]:
        u,v,N=gen2(L,rho,seed); h,hmax=heights_longest(u,v)
        x=(u-v)/2
        dh=4; layer=h//dh; nl=int(layer.max())+1
        rows=[]; cols=[]
        layers_idx=[np.where(layer==k)[0] for k in range(nl)]
        # spatial edges: consecutive in x within layer if gap not huge
        for idxs in layers_idx:
            if len(idxs)<2: continue
            order=idxs[np.argsort(x[idxs])]; xs=x[order]; gaps=np.diff(xs); med=np.median(gaps) if len(gaps) else 0
            for a,b,g in zip(order[:-1],order[1:],gaps):
                if med==0 or g<6*med:
                    rows.append(a); cols.append(b)
        # temporal edges: nearest in x between consecutive layers
        for k in range(nl-1):
            A=layers_idx[k]; B=layers_idx[k+1]
            if len(A)==0 or len(B)==0: continue
            xa=x[A]; xb=x[B]
            oa=np.argsort(xa); ob=np.argsort(xb); A=A[oa]; B=B[ob]; xa=xa[oa]; xb=xb[ob]
            # each in B to nearest in A
            pos=np.searchsorted(xa,xb)
            for jj,p in enumerate(B):
                cand=[]
                if pos[jj]<len(A): cand.append(A[pos[jj]])
                if pos[jj]>0: cand.append(A[pos[jj]-1])
                if cand:
                    q=min(cand,key=lambda qq: abs(x[qq]-x[p])); rows.append(p); cols.append(q)
            # each in A to nearest in B
            pos=np.searchsorted(xb,xa)
            for ii,p in enumerate(A):
                cand=[]
                if pos[ii]<len(B): cand.append(B[pos[ii]])
                if pos[ii]>0: cand.append(B[pos[ii]-1])
                if cand:
                    q=min(cand,key=lambda qq: abs(x[qq]-x[p])); rows.append(p); cols.append(q)
        rows=np.array(rows); cols=np.array(cols)
        A=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N)); A=A+A.T; A.data[:]=1.0; A.setdiag(0); A.eliminate_zeros()
        ncomp,_=csgraph.connected_components(A,directed=False)
        deg=np.asarray(A.sum(axis=1)).ravel(); deg[deg==0]=1
        Dm12=sp.diags(1/np.sqrt(deg))
        # Hutchinson trace of lazy walk P=(I+S)/2
        R=32; r=np.random.default_rng(99); Z=r.choice([-1.0,1.0],size=(N,R)); V=Z.copy()
        rec_steps=[1,2,3,5,8,12,20,30,50,80,120,180,250]
        traces={}
        for step in range(1,max(rec_steps)+1):
            SV=Dm12@(A@(Dm12@V)); V=(V+SV)/2
            if step in rec_steps:
                traces[step]=float(np.mean(np.sum(Z*V,axis=0))/N)
        steps=np.array(sorted(traces),float); pt=np.array([traces[int(s)] for s in steps])
        sel=(steps>=5)&(steps<=120)&(pt>5.0/N)&(pt>0)
        slope=np.polyfit(np.log(steps[sel]),np.log(pt[sel]),1)[0] if np.sum(sel)>=3 else np.nan
        print(f' L={L} N={N} hmax={hmax} layers={nl} edges={A.nnz//2} avgdeg={A.nnz/N:.2f} components={ncomp}')
        print(f'  return probs: {[(int(s),round(float(traces[int(s)]),6)) for s in steps]}')
        print(f'  fit slope={slope:.3f} -> spectral_dim={-2*slope:.3f} (fit steps {steps[sel].astype(int) if np.any(sel) else []})')

    # ---------- Step 3: thickened-antichain nerve homology ----------
    print('\n=== STEP 3: thickened-antichain nerve homology (2D slice) ===')
    L=3.5; u,v,N=gen2(L,rho,902); h,hmax=heights_longest(u,v); s=u+v
    band=np.where(np.abs(s-L)<0.08)[0]
    band=band[np.argsort(u[band])]
    A=[]; lastv=np.inf
    for p in band:
        if v[p]<lastv:
            A.append(int(p)); lastv=v[p]
    # thin to at most 48 by stride (still an antichain subset)
    if len(A)>48:
        pick=np.linspace(0,len(A)-1,48).round().astype(int); A=[A[i] for i in sorted(set(pick))]
    A=np.array(A); M=len(A); print(f' antichain size M={M} (band points {len(band)})')
    # comparability matrix p<=q iff u_p<=u_q and v_p<=v_q
    def le(p,q): return (u[p]<=u[q]) and (v[p]<=v[q])
    # height distance to A (min |h(p)-h(a)| over comparable a)
    distA=np.full(N,10**9)
    for a in A:
        comp=((u<=u[a])&(v<=v[a]))|((u>=u[a])&(v>=v[a]))
        d=np.abs(h-h[a]); distA[comp]=np.minimum(distA[comp],d[comp])

    def gf2_rank(cols):
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c^=basis[p]
                else: basis[p]=c; rank+=1; break
        return rank

    for r in [0,1,2,4,7,11,16,24,32,48]:
        thick=np.where(distA<=r)[0]
        pos={int(p):i for i,p in enumerate(thick)}
        U=[]
        for a in A:
            mask=0
            # elements comparable to a within thickened set
            for p in thick:
                if le(p,a) or le(a,p): mask |= (1<<pos[int(p)])
            U.append(mask)
        edges=[]; eidx={}
        parent=list(range(M))
        def find(z):
            while parent[z]!=z:
                parent[z]=parent[parent[z]]; z=parent[z]
            return z
        for i in range(M):
            for j in range(i+1,M):
                if U[i]&U[j]:
                    eidx[(i,j)]=len(edges); edges.append((i,j))
                    ri,rj=find(i),find(j)
                    if ri!=rj: parent[rj]=ri
        b0=len(set(find(i) for i in range(M)))
        cols=[]
        for i in range(M):
            for j in range(i+1,M):
                if (i,j) not in eidx: continue
                for k in range(j+1,M):
                    if (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
                        cmask=0
                        for e in [(j,k),(i,k),(i,j)]: cmask |= (1<<eidx[e])
                        cols.append(cmask)
        rank2=gf2_rank(cols); E=len(edges); b1=E-M+b0-rank2
        print(f' r={r:2d} thickened={len(thick):4d} nerve: V={M} E={E} triangles={len(cols)} b0={b0} b1={b1}')

    # ---------- Step 4: 3D dimension estimators ----------
    print('\n=== STEP 4: 3D dimension estimators ===')
    def gen3(T,rho3,seed):
        r=np.random.default_rng(seed)
        V=np.pi*T**3/12; Ntarget=int(round(rho3*V)); pts=[]
        while sum(len(p) for p in pts)<Ntarget:
            m=4096
            t=r.random(m)*T; x=(r.random(m)-0.5)*T; y=(r.random(m)-0.5)*T
            rad=np.sqrt(x*x+y*y); lim=np.minimum(t,T-t); keep=rad<=lim
            pts.append(np.column_stack([t[keep],x[keep],y[keep]]))
        P=np.vstack(pts)[:Ntarget]
        P=P[np.argsort(P[:,0])]
        return P,Ntarget

    def chain_and_relations_3d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
        for i in range(N):
            if i>0:
                dt=t[i]-t[:i]; d=np.sqrt(np.sum((X[:i]-X[i])**2,axis=1)); m=dt>=d
                rel+=int(np.sum(m)); Larr[i]=(np.max(Larr[:i][m])+1) if np.any(m) else 1
            else:
                Larr[i]=1
        return int(Larr.max()), rel/(N*(N-1)/2)

    rho3=150.0; rows3=[]
    for idx,T in enumerate([2.0,2.5,3.0,3.5,4.0]):
        P,N=gen3(T,rho3,1200+idx); Lc,frac=chain_and_relations_3d(P); rows3.append((T,N,Lc,frac))
        print(f' T={T} N={N} longest={Lc} L/N^(1/3)={Lc/N**(1/3):.3f} comparable_frac={frac:.4f}')
    Ns=np.array([r[1] for r in rows3],float); Lcs=np.array([r[2] for r in rows3],float)
    slope=np.polyfit(np.log(Ns),np.log(Lcs),1)[0]
    print(f' FIT logL vs logN slope={slope:.3f} -> d_chain={1/slope:.3f} (expect ~3)')
    print(f' comparable fraction mean={np.mean([r[3] for r in rows3]):.4f}')

# ===== phase1_mincut.py =====
if False:  # archived verbatim: phase1_mincut.py
    import numpy as np, sys
    sys.setrecursionlimit(10000)

    def gen(L,rho,seed):
        r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0],pts[:,1],N

    def cover_edges(u,v):
        N=len(u); edges=[]
        for i in range(N):
            fut=v[i+1:]
            if len(fut)==0: continue
            mask=fut>v[i]; vals=np.where(mask,fut,np.inf); cum=np.minimum.accumulate(vals)
            prevmin=np.empty_like(cum); prevmin[0]=np.inf; prevmin[1:]=cum[:-1]
            js=np.where(mask & (fut<prevmin))[0]+i+1
            for j in js: edges.append((i,int(j)))
        return edges

    class Dinic:
        def __init__(self,n):
            self.n=n; self.g=[[] for _ in range(n)]
        def add_edge(self,fr,to,cap):
            fwd=[to,cap,None]  # to,cap,rev index placeholder
            rev=[fr,0,fwd]
            fwd[2]=rev
            self.g[fr].append(fwd); self.g[to].append(rev)
        def bfs(self,s,t):
            self.level=[-1]*self.n; q=[s]; self.level[s]=0
            for v in q:
                for to,cap,rev in self.g[v]:
                    if cap>0 and self.level[to]<0:
                        self.level[to]=self.level[v]+1; q.append(to)
            return self.level[t]>=0
        def dfs(self,v,t,f):
            if v==t: return f
            for i in range(self.it[v],len(self.g[v])):
                self.it[v]=i; to,cap,rev=self.g[v][i]
                if cap>0 and self.level[v]<self.level[to]:
                    ret=self.dfs(to,t,min(f,cap))
                    if ret:
                        # update
                        self.g[v][i][1]-=ret; rev[1]+=ret; return ret
            return 0
        def maxflow(self,s,t):
            flow=0; INF=10**9
            while self.bfs(s,t):
                self.it=[0]*self.n
                while True:
                    f=self.dfs(s,t,INF)
                    if not f: break
                    flow+=f
            return flow

    seedmap={2.0:100,2.5:101,3.0:102,3.5:103,4.0:104,5.0:105}
    for L in [3.5,4.0,5.0]:
        u,v,N=gen(L,120.0,seedmap[L]); edges=cover_edges(u,v)
        indeg=np.zeros(N,int); outdeg=np.zeros(N,int)
        for a,b in edges: outdeg[a]+=1; indeg[b]+=1
        S=N; T=N+1; din=Dinic(N+2); INF=N+5
        for a,b in edges: din.add_edge(a,b,1)
        mins=np.where(indeg==0)[0]; maxs=np.where(outdeg==0)[0]
        for a in mins: din.add_edge(S,int(a),INF)
        for a in maxs: din.add_edge(int(a),T,INF)
        val=din.maxflow(S,T)
        print(f'L={L} N={N} edges={len(edges)} minima={len(mins)} maxima={len(maxs)} directed_mincut={val} cut/(L/ell0)={val/(L*np.sqrt(120)):.3f}')

# ===== phase20_cutoff.py =====
if False:  # archived verbatim: phase20_cutoff.py
    import numpy as np
    from scipy.spatial import cKDTree
    from pathlib import Path as _P; exec(open(_P(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    T=6.0; rho=70.0; ell=rho**-0.25
    P,N=gen4(T,rho,8406); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
    t=P[:,0]; X=P[:,1:]; rad=np.linalg.norm(X,axis=1)
    print(f'N={N} hmax={nl} kmid={kmid} ell={ell:.3f}')
    for cutmul in [1.5,2.0,3.0,4.0,6.0,10.0]:
        cutoff=cutmul*ell; edges=[]
        for lev in [kmid-1,kmid]:
            A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
            treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=cutoff)
            for ii,p in enumerate(A):
                for jj in pairs[ii]:
                    q=B[jj]
                    if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2):
                        edges.append((int(p),int(q)))
        out=[]
        for rb in [1.2,1.6]:
            inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
            coeff=c/((4*np.pi*rb*rb)/ell**2)/2  # per interface (2 interfaces)
            out.append(f'r={rb}: {c} links, per-interface coeff={coeff:.3f}')
        print(f'cutoff={cutmul}ell ({cutoff:.2f}): total_links={len(edges)} | ' + ' | '.join(out))

# ===== phase21_links_large.py =====
if False:  # archived verbatim: phase21_links_large.py
    import numpy as np
    from scipy.spatial import cKDTree
    from pathlib import Path as _P; exec(open(_P(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    for (T,Ntarget,radii) in [(9.0,15000,[1.2,1.8,2.4,3.0]),(12.0,15000,[1.6,2.4,3.2,4.0])]:
        V=np.pi*T**4/24; rho=Ntarget/V; ell=rho**-0.25
        for seed in [8600,8601]:
            P,N=gen4(T,rho,seed+int(T*100)); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
            t=P[:,0]; X=P[:,1:]; rad=np.linalg.norm(X,axis=1)
            edges=[]
            for lev in [kmid-1,kmid]:
                A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
                treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=4*ell)
                for ii,p in enumerate(A):
                    for jj in pairs[ii]:
                        q=B[jj]
                        if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2):
                            edges.append((int(p),int(q)))
            print(f'T={T} rho={rho:.2f} ell={ell:.3f} seed={seed} N={N} hmax={nl} links={len(edges)}')
            for rb in radii:
                inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
                area=4*np.pi*rb*rb; coeff=c/(area/ell**2)/2
                print(f'  r={rb} (r/ell={rb/ell:.2f}): links={c} per-interface coeff={coeff:.3f}')

# ===== phase22_flatball.py =====
if False:  # archived verbatim: phase22_flatball.py
    import numpy as np

    def run(seed):
        r=np.random.default_rng(seed); Tt=12.0; C=12.0; N=15000
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2>=dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        rho=N/(Tt*C*C); ell=rho**-0.25; nl=int(H.max())+1; kmid=nl//2
        rad=np.sqrt(np.minimum(x,C-x)**2+np.minimum(y,C-y)**2)  # distance from (0,0) on torus
        edges=[]
        for lev in [kmid-1,kmid]:
            A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
            dx=np.abs(x[B][None,:]-x[A][:,None]); dx=np.minimum(dx,C-dx)
            dy=np.abs(y[B][None,:]-y[A][:,None]); dy=np.minimum(dy,C-dy)
            dsp=np.sqrt(dx*dx+dy*dy); dt=t[B][None,:]-t[A][:,None]
            m=(dsp<=4*ell)&(dt*dt>=dsp*dsp)
            ii,jj=np.where(m)
            for a,b in zip(A[ii],B[jj]): edges.append((int(a),int(b)))
        print(f'seed={seed} N={N} rho={rho:.2f} ell={ell:.3f} hmax={nl} kmid={kmid} height1_links={len(edges)}')
        for rb in [1.5,2.5,3.5,4.5]:
            inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
            area=2*np.pi*rb; coeff=c/(area/ell)/2  # boundary is a circle in 3D spacetime
            print(f'  r={rb} (r/ell={rb/ell:.2f}): links={c} per-interface coeff={coeff:.3f}')

    for sd in [8600,8601]:
        run(sd)

# ===== phase22_scaling.py =====
if False:  # archived verbatim: phase22_scaling.py
    import numpy as np

    print('XX chain correlator convergence to infinite-chain / Dirac form')
    # sites j=1..N, modes m=1..N/2 occupied (energies -2cos(pi m/(N+1)) < 0 for m<(N+1)/2)
    for N in [200,400,800,1600,3200]:
        modes=np.arange(1,N//2+1)
        j0=N//2  # centre site (1-indexed count)
        sites=np.arange(j0-20,j0+21)
        # phi_m(j)=sqrt(2/(N+1)) sin(pi m j/(N+1)); C(j0+r,j0)=sum_occ phi_m(j0+r)phi_m(j0)
        Phi=np.sqrt(2/(N+1))*np.sin(np.pi*np.outer(modes,sites)/(N+1))
        phi0=np.sqrt(2/(N+1))*np.sin(np.pi*modes*j0/(N+1))
        C=Phi.T@phi0  # C(site, centre)
        r=np.arange(-20,21)
        Cinf=np.full_like(r,0.5,dtype=float); nz=r!=0; Cinf[nz]=np.sin(np.pi*r[nz]/2)/(np.pi*r[nz])
        err=np.max(np.abs(C-Cinf))
        # envelope (right mover): multiply by exp(-i kF r), kF=pi/2; compare magnitude decay 1/(2 pi r) for large r envelope of full C
        print(f' N={N}: max|C_N-C_inf| (r<=20) = {err:.2e}')
    print('C_inf(r)=sin(pi r/2)/(pi r) (r!=0), 1/2 (r=0): lattice Fermi-sea correlator = Dirac right+left movers with v=2.')

# ===== phase23_flat4d.py =====
if False:  # archived verbatim: phase23_flat4d.py
    import numpy as np

    def run(seed):
        r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
        t=r.random(N)*Tt; X=r.random((N,3))*C
        order=np.argsort(t); t=t[order]; X=X[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
            dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        rho=N/(Tt*C**3); ell=rho**-0.25; nl=int(H.max())+1; kmid=nl//2
        # distance from origin (0,0,0) on torus
        d0=np.minimum(X,C-X); rad=np.sqrt(np.sum(d0*d0,axis=1))
        edges=[]
        for lev in [kmid-1,kmid]:
            A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
            dx=np.abs(X[B][None,:,:]-X[A][:,None,:]); dx=np.minimum(dx,C-dx)
            dsp=np.sqrt(np.sum(dx*dx,axis=2)); dt=t[B][None,:]-t[A][:,None]
            m=(dsp<=4*ell)&(dt>=dsp)
            ii,jj=np.where(m)
            for a,b in zip(A[ii],B[jj]): edges.append((int(a),int(b)))
        print(f'seed={seed} N={N} rho={rho:.3f} ell={ell:.3f} hmax={nl} kmid={kmid} height1_links={len(edges)}')
        for rb in [1.8,2.7,3.6,4.5]:
            inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
            area=4*np.pi*rb*rb; coeff=c/(area/ell**2)/2
            print(f'  r={rb} (r/ell={rb/ell:.2f}): links={c} per-interface coeff={coeff:.3f}')

    for sd in [8600,8601]:
        run(sd)

# ===== phase24_tick.py =====
if False:  # archived verbatim: phase24_tick.py
    import numpy as np
    from scipy.spatial import cKDTree
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    print('=== Diamond geometry (T=9) boundary link proper times ===')
    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
    t=P[:,0]; X=P[:,1:]; rad=np.linalg.norm(X,axis=1)
    edges=[]
    for lev in [kmid-1,kmid]:
        A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
        treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=4*ell)
        for ii,p in enumerate(A):
            for jj in pairs[ii]:
                q=B[jj]
                if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2): edges.append((int(p),int(q)))
    for rb in [2.4]:
        inside=rad<=rb; bnd=[(a,b) for a,b in edges if inside[a]!=inside[b]]
        dtau=np.array([np.sqrt(max((t[b]-t[a])**2-np.sum((X[b]-X[a])**2),0.0)) for a,b in bnd])
        area=4*np.pi*rb*rb; coeff=len(bnd)/(area/ell**2)/2
        print(f' r={rb}: links={len(bnd)} coeff/interface={coeff:.3f} mean_dtau/ell={np.mean(dtau)/ell:.3f} median={np.median(dtau)/ell:.3f} coeff_per_dtau={coeff/(np.mean(dtau)/ell):.3f}')

    print('\n=== Flat periodic geometry boundary link proper times ===')
    for seed in [8600]:
        r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
        t=r.random(N)*Tt; X=r.random((N,3))*C
        order=np.argsort(t); t=t[order]; X=X[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
            dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        rho2=N/(Tt*C**3); ell2=rho2**-0.25; nl=int(H.max())+1; kmid=nl//2
        d0=np.minimum(X,C-X); rad=np.sqrt(np.sum(d0*d0,axis=1))
        edges=[]
        for lev in [kmid-1,kmid]:
            A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
            dx=np.abs(X[B][None,:,:]-X[A][:,None,:]); dx=np.minimum(dx,C-dx)
            dsp=np.sqrt(np.sum(dx*dx,axis=2)); dt=t[B][None,:]-t[A][:,None]
            m=(dsp<=4*ell2)&(dt>=dsp); ii,jj=np.where(m)
            for a,b in zip(A[ii],B[jj]): edges.append((int(a),int(b)))
        for rb in [2.7,3.6]:
            inside=rad<=rb; bnd=[(a,b) for a,b in edges if inside[a]!=inside[b]]
            dtau=np.array([np.sqrt(max((t[b]-t[a])**2-np.sum((np.minimum(np.abs(X[b]-X[a]),C-np.abs(X[b]-X[a])))**2),0.0)) for a,b in bnd])
            area=4*np.pi*rb*rb; coeff=len(bnd)/(area/ell2**2)/2
            print(f' r={rb}: links={len(bnd)} coeff/interface={coeff:.3f} mean_dtau/ell={np.mean(dtau)/ell2:.3f} median={np.median(dtau)/ell2:.3f} coeff_per_dtau={coeff/(np.mean(dtau)/ell2):.3f}')

# ===== phase25_density.py =====
if False:  # archived verbatim: phase25_density.py
    import numpy as np

    def run(Ntarget,seed=8600):
        r=np.random.default_rng(seed); Tt=12.0; C=10.0
        t=r.random(Ntarget)*Tt; X=r.random((Ntarget,3))*C
        order=np.argsort(t); t=t[order]; X=X[order]
        H=np.empty(Ntarget,dtype=int)
        for i in range(Ntarget):
            if i==0: H[i]=1; continue
            dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
            dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        rho=Ntarget/(Tt*C**3); ell=rho**-0.25; nl=int(H.max())+1; kmid=nl//2
        d0=np.minimum(X,C-X); rad=np.sqrt(np.sum(d0*d0,axis=1))
        edges=[]
        for lev in [kmid-1,kmid]:
            A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
            dx=np.abs(X[B][None,:,:]-X[A][:,None,:]); dx=np.minimum(dx,C-dx)
            dsp=np.sqrt(np.sum(dx*dx,axis=2)); dt=t[B][None,:]-t[A][:,None]
            m=(dsp<=4*ell)&(dt>=dsp); ii,jj=np.where(m)
            for a,b in zip(A[ii],B[jj]): edges.append((int(a),int(b)))
        print(f'N={Ntarget} rho={rho:.3f} ell={ell:.3f} hmax={nl} links={len(edges)}')
        for rmult in [3.0,4.0]:
            rb=rmult*ell; inside=rad<=rb
            bnd=[(a,b) for a,b in edges if inside[a]!=inside[b]]
            area=4*np.pi*rb*rb; coeff=len(bnd)/(area/ell**2)/2
            dtau=np.array([np.sqrt(max((t[b]-t[a])**2-np.sum((np.minimum(np.abs(X[b]-X[a]),C-np.abs(X[b]-X[a])))**2),0.0)) for a,b in bnd]) if bnd else np.array([np.nan])
            print(f'  r/ell={rmult}: links={len(bnd)} coeff/interface={coeff:.3f} mean_dtau/ell={np.mean(dtau)/ell:.3f} coeff_per_dtau={coeff/(np.mean(dtau)/ell):.3f}')

    for N in [7500,15000,30000]:
        run(N)

# ===== phase26_holdout.py =====
if False:  # archived verbatim: phase26_holdout.py
    import numpy as np, itertools
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    from ripser import ripser
    from pathlib import Path
    exec(open(Path(r'D:\Projects\PHYSICS\Entanglement\phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    print('=== Holdout replication (fresh seeds) ===')
    # --- 2D dimension ---
    class BITMax:
        def __init__(self,n): self.n=n; self.a=[0]*(n+1)
        def query(self,i):
            if i<0: return 0
            i+=1; r=0
            while i>0:
                r=max(r,self.a[i]); i-=i&-i
            return r
        def update(self,i,val):
            i+=1
            while i<=self.n:
                if val>self.a[i]: self.a[i]=val
                i+=i&-i
    # fix BITMax indexing (1-based storage a[i] for i in 1..n): use simple O(N^2) DP instead for clarity
    def longest2d(u,v):
        order=np.argsort(u); vv=v[order]; N=len(vv); L=np.ones(N,dtype=int)
        for i in range(N):
            m=vv[:i]<=vv[i]
            if np.any(m): L[i]=np.max(L[:i][m])+1
        return int(L.max())

    def gen2(L,rho,seed):
        r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy(),N

    rows=[]
    for i,L in enumerate([2.5,3.5,4.5]):
        u,v,N=gen2(L,120.0,21000+i); Lc=longest2d(u,v)
        # comparable fraction via sorting trick O(N log N) with sorted list quantiles: use O(N^2) numpy for N~2400? use BIT sum inline
        comp={val:k for k,val in enumerate(np.unique(v))}
        bit=[0]*(len(comp)+2)
        def bit_add(k):
            k+=1
            while k<len(bit): bit[k]+=1; k+=k&-k
        def bit_sum(k):
            k+=1; s=0
            while k>0: s+=bit[k]; k-=k&-k
            return s
        total=0; ins=0
        for vv in v[::-1]:  # descending u (u ascending array reversed)
            idx=comp[vv]; total+=ins-bit_sum(idx-1); bit_add(idx); ins+=1
        frac=total/(N*(N-1)/2); rows.append((N,Lc)); print(f'2D L={L} N={N} longest={Lc} frac={frac:.4f}')
    Ns=np.array([r[0] for r in rows],float); Lcs=np.array([r[1] for r in rows],float)
    print(f' 2D d_chain={1/np.polyfit(np.log(Ns),np.log(Lcs),1)[0]:.3f}')

    # --- 3D dimension ---
    def gen3(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**3/12; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=8192; t=r.random(m)*T; xy=(r.random((m,2))-0.5)*T
            rad2=np.sum(xy*xy,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            pts.append(np.column_stack([t[keep],xy[keep]])); got+=int(np.sum(keep))
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def chain_rel(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
        for i in range(N):
            if i==0: Larr[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            c=np.count_nonzero(m); rel+=int(c); Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
        return int(Larr.max()), rel/(N*(N-1)/2)

    rows=[]
    for i,T in enumerate([3.0,4.0,5.0]):
        P,N=gen3(T,150.0,22000+i); Lc,frac=chain_rel(P); rows.append((N,Lc)); print(f'3D T={T} N={N} longest={Lc} frac={frac:.4f}')
    Ns=np.array([r[0] for r in rows],float); Lcs=np.array([r[1] for r in rows],float)
    print(f' 3D d_chain={1/np.polyfit(np.log(Ns),np.log(Lcs),1)[0]:.3f}')

    # --- 4D spot check ---
    for sd in [23000,23001]:
        P4,N=gen4(6.0,70.0,sd); H=heights_nd(P4)
        # comparable fraction via chain_rel-like count using heights_nd internals: recompute quickly O(N^2) chunked by rows in blocks
        t=P4[:,0]; X=P4[:,1:]; rel=0
        for i in range(N):
            if i==0: continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); rel+=int(np.count_nonzero((t[i]-t[:i])**2>=d2))
        print(f'4D seed={sd} N={N} longest={int(H.max())} L/N^1/4={H.max()/N**0.25:.3f} frac={rel/(N*(N-1)/2):.4f}')

    # --- BW kernel velocity at fresh N=1500, L=200 ---
    print('BW kernel velocity (fresh N=1500, L=200):')
    N=1500; L=200
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    start=(N-L)//2; A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13); K=V@np.diag(np.log((1-nuc)/nuc))@V.T
    j0=L//2; v=0.0
    for d in range(1,L,2):
        if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
    print(f' v_kernel={v:.2f} piR={np.pi*L/2:.2f} ratio={v/(np.pi*L/2):.3f}')

    # --- Torus persistence fresh seed ---
    print('Torus persistence (fresh seed 1234):')
    r=np.random.default_rng(1234); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
        m=(t[i]-t[:i])**2>=dx*dx+dy*dy
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
    coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
    dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
    dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
    Dsp=np.sqrt(dx*dx+dy*dy); rows=[]; cols=[]; data=[]
    for lev in range(kmid-2,kmid+3):
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
        for ii,a in enumerate(idxs):
            for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
    for lev in range(kmid-2,kmid+2):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
        for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T); Dg=dijkstra(G,directed=False)
    res=ripser(Dg,distance_matrix=True,maxdim=2,thresh=1.3)
    for dim in [1,2]:
        bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
        print(f' dim{dim} top persistences={[round(float(pers[i]),3) for i in o[:4]]}')

# ===== phase27_dimfit.py =====
if False:  # archived verbatim: phase27_dimfit.py
    import numpy as np

    print('=== 2D wide-N longest-chain fit with Ulam correction ===')
    def longest2d(u,v):
        order=np.argsort(u); vv=v[order]; N=len(vv); L=np.ones(N,dtype=int)
        for i in range(N):
            m=vv[:i]<=vv[i]
            if np.any(m): L[i]=np.max(L[:i][m])+1
        return int(L.max())

    def gen2_exact(Lbox,Nt,seed):
        r=np.random.default_rng(seed); pts=r.random((Nt,2))*Lbox
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy()

    rows=[]
    for Nt in [250,500,1000,2000,4000,8000]:
        Ls=[]
        for sd in [31000,31001]:
            u,v=gen2_exact(4.0,Nt,sd+Nt); Ls.append(longest2d(u,v))
        Lm=float(np.mean(Ls)); rows.append((Nt,Lm))
        print(f' N={Nt} <L>={Lm:.2f} L/sqrtN={Lm/np.sqrt(Nt):.3f} values={Ls}')
    Ns=np.array([r[0] for r in rows],float); Lms=np.array([r[1] for r in rows])
    slope=np.polyfit(np.log(Ns),np.log(Lms),1)[0]
    # corrected model L/sqrtN = a + b*N^{-1/3}
    x=Ns**(-1/3); y=Lms/np.sqrt(Ns); b,a=np.polyfit(x,y,1)
    print(f' pure-power slope={slope:.3f} -> d={1/slope:.3f}')
    print(f' Ulam-corrected fit: L/sqrtN = {a:.3f} + {b:.3f}*N^(-1/3)  (expect a~2)')

    print('\n=== 3D wide-N fit with log correction ===')
    def gen3_exact(T,Nt,seed):
        r=np.random.default_rng(seed); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xy=(r.random((m,2))-0.5)*T
            rad2=np.sum(xy*xy,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            pts.append(np.column_stack([t[keep],xy[keep]])); got+=int(np.sum(keep))
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])]

    def longest3d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: Larr[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); m=(t[i]-t[:i])**2>=d2
            Larr[i]=(np.max(Larr[:i][m])+1) if np.any(m) else 1
        return int(Larr.max())

    rows=[]
    for Nt,nseed in [(500,2),(1500,2),(4000,2),(10000,1),(20000,1)]:
        Ls=[]
        for sd in range(nseed):
            P=gen3_exact(5.0,Nt,32000+Nt//100+sd); Ls.append(longest3d(P))
        Lm=float(np.mean(Ls)); rows.append((Nt,Lm))
        print(f' N={Nt} <L>={Lm:.2f} L/N^(1/3)={Lm/Nt**(1/3):.3f} values={Ls}')
    Ns=np.array([r[0] for r in rows],float); Lms=np.array([r[1] for r in rows])
    slope=np.polyfit(np.log(Ns),np.log(Lms),1)[0]
    alpha=np.polyfit(np.log(np.log(Ns)),np.log(Lms)-np.log(Ns)/3,1)[0]
    print(f' pure-power slope={slope:.3f} -> d={1/slope:.3f}')
    print(f' fixed-1/3 log correction alpha={alpha:.3f}')

# ===== phase28_thermal.py =====
if False:  # archived verbatim: phase28_thermal.py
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

# ===== phase29_thermal_formula.py =====
if False:  # archived verbatim: phase29_thermal_formula.py
    import numpy as np

    N=800; L=80; R=L/2; vF=2.0
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    evals,vec=np.linalg.eigh(H1)
    start=(N-L)//2; A=np.arange(start,start+L); j0=L//2
    print('beta   v_kernel   vF*beta*tanh(piR/(vF*beta))   rel_err')
    for beta in [np.inf,80.0,60.0,40.0,30.0,20.0,15.0,10.0,7.0,5.0,3.0,2.0,1.0]:
        if np.isinf(beta):
            f=(evals<0).astype(float); pred=np.pi*R
        else:
            f=1.0/(np.exp(np.clip(beta*evals,-60,60))+1.0); pred=vF*beta*np.tanh(np.pi*R/(vF*beta))
        C=(vec*f)@vec.T; CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-12,1-1e-12)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.T
        v=0.0
        for d in range(1,L,2):
            if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
        print(f'{beta:>6}  {v:10.3f}  {pred:10.3f}  {abs(v-pred)/pred:.2e}')

# ===== phase2_all.py =====
if False:  # archived verbatim: phase2_all.py
    import numpy as np, sys
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph
    sys.setrecursionlimit(100000)

    class BITMax:
        def __init__(self,n): self.n=n; self.a=[0]*(n+1)
        def query(self,i):
            if i<0: return 0
            i+=1; r=0
            while i>0:
                if self.a[i]>r: r=self.a[i]
                i-=i&-i
            return r
        def update(self,i,val):
            i+=1
            while i<=self.n:
                if val>self.a[i]: self.a[i]=val
                i+=i&-i

    def gen2(L,rho,seed):
        r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]
        return pts[:,0].copy(),pts[:,1].copy(),N

    def heights_longest(u,v):
        comp={val:i for i,val in enumerate(np.unique(v))}; bit=BITMax(len(comp)); h=np.empty(len(u),dtype=int); N=len(u); i=0
        while i<N:
            j=i
            while j<N and u[j]==u[i]: j+=1
            vals=[]
            for k in range(i,j):
                cur=bit.query(comp[v[k]])+1; h[k]=cur; vals.append((comp[v[k]],cur))
            for idx,val in vals: bit.update(idx,val)
            i=j
        return h,int(h.max()) if N else 0

    def gf2_rank(cols):
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c^=basis[p]
                else: basis[p]=c; rank+=1; break
        return rank

    def homology_from_U(U):
        M=len(U); parent=list(range(M))
        def find(z):
            while parent[z]!=z:
                parent[z]=parent[parent[z]]; z=parent[z]
            return z
        edges=[]; eidx={}
        for i in range(M):
            for j in range(i+1,M):
                if U[i]&U[j]:
                    eidx[(i,j)]=len(edges); edges.append((i,j)); ri,rj=find(i),find(j)
                    if ri!=rj: parent[rj]=ri
        b0=len(set(find(i) for i in range(M))); E=len(edges)
        if E==M*(M-1)//2:
            return b0,0,E,0
        cols=[]
        for i in range(M):
            for j in range(i+1,M):
                if (i,j) not in eidx: continue
                for k in range(j+1,M):
                    if (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
                        cm=0
                        for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
                        cols.append(cm)
        b1=E-M+b0-gf2_rank(cols)
        return b0,b1,E,len(cols)

    # ---------- 1) stacked-slice D, multi-seed ----------
    print('=== A. Stacked-slice D multi-seed ===')
    def stacked_ds(L,rho,seed):
        u,v,N=gen2(L,rho,seed); h,hmax=heights_longest(u,v); x=(u-v)/2
        dh=4; layer=h//dh; nl=int(layer.max())+1
        layers=[np.where(layer==k)[0] for k in range(nl)]; rows=[]; cols=[]
        for idxs in layers:
            if len(idxs)<2: continue
            order=idxs[np.argsort(x[idxs])]; xs=x[order]; gaps=np.diff(xs); med=np.median(gaps)
            for a,b,g in zip(order[:-1],order[1:],gaps):
                if med==0 or g<6*med: rows.append(a); cols.append(b)
        for k in range(nl-1):
            A=layers[k]; B=layers[k+1]
            if len(A)==0 or len(B)==0: continue
            oa=np.argsort(x[A]); ob=np.argsort(x[B]); A=A[oa]; B=B[ob]; xa=x[A]; xb=x[B]
            pos=np.searchsorted(xa,xb)
            for jj,p in enumerate(B):
                cand=[]
                if pos[jj]<len(A): cand.append(A[pos[jj]])
                if pos[jj]>0: cand.append(A[pos[jj]-1])
                q=min(cand,key=lambda qq: abs(x[qq]-x[p])); rows.append(p); cols.append(q)
            pos=np.searchsorted(xb,xa)
            for ii,p in enumerate(A):
                cand=[]
                if pos[ii]<len(B): cand.append(B[pos[ii]])
                if pos[ii]>0: cand.append(B[pos[ii]-1])
                q=min(cand,key=lambda qq: abs(x[qq]-x[p])); rows.append(p); cols.append(q)
        rows=np.array(rows); cols=np.array(cols)
        Amat=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N)); Amat=Amat+Amat.T; Amat.data[:]=1.0; Amat.setdiag(0); Amat.eliminate_zeros()
        ncomp,_=csgraph.connected_components(Amat,directed=False)
        deg=np.asarray(Amat.sum(axis=1)).ravel(); deg[deg==0]=1; Dm12=sp.diags(1/np.sqrt(deg))
        R=24; r=np.random.default_rng(99); Z=r.choice([-1.0,1.0],size=(N,R)); V=Z.copy(); traces={}
        rec=[5,8,12,20,30,50,80,120]
        for step in range(1,121):
            V=(V+Dm12@(Amat@(Dm12@V)))/2
            if step in rec: traces[step]=float(np.mean(np.sum(Z*V,axis=0))/N)
        steps=np.array(rec,float); pt=np.array([traces[int(s)] for s in rec])
        sel=pt>5.0/N
        slope=np.polyfit(np.log(steps[sel]),np.log(pt[sel]),1)[0]
        return -2*slope,Amat.nnz/N,ncomp,N

    for L,seeds in [(3.0,[310,311,312]),(4.0,[410,411,412])]:
        vals=[]
        for sd in seeds:
            ds,ad,nc,N=stacked_ds(L,120.0,sd); vals.append(ds)
            print(f' L={L} seed={sd} N={N} avgdeg={ad:.2f} comp={nc} d_s={ds:.3f}')
        print(f' -> L={L}: mean d_s={np.mean(vals):.3f} +- {np.std(vals,ddof=1):.3f}')

    # ---------- 2) nerve homology multi-seed (interval slice) ----------
    print('\n=== B. Thickened-antichain nerve, multi-seed ===')
    def nerve_seed(seed):
        L=3.5; rho=120.0; u,v,N=gen2(L,rho,seed); h,hmax=heights_longest(u,v); s=u+v
        band=np.where(np.abs(s-L)<0.08)[0]; band=band[np.argsort(u[band])]
        A=[]; lastv=np.inf
        for p in band:
            if v[p]<lastv: A.append(int(p)); lastv=v[p]
        if len(A)>48:
            pick=np.linspace(0,len(A)-1,48).round().astype(int); A=[A[i] for i in sorted(set(pick))]
        A=np.array(A)
        def le(p,q): return (u[p]<=u[q]) and (v[p]<=v[q])
        distA=np.full(N,10**9)
        for a in A:
            comp=((u<=u[a])&(v<=v[a]))|((u>=u[a])&(v>=v[a])); d=np.abs(h-h[a]); distA[comp]=np.minimum(distA[comp],d[comp])
        out=[]
        for r in [0,1,2,4,8,16,32]:
            thick=np.where(distA<=r)[0]; pos={int(p):i for i,p in enumerate(thick)}; U=[]
            for a in A:
                mask=0
                for p in thick:
                    if le(p,a) or le(a,p): mask|=(1<<pos[int(p)])
                U.append(mask)
            b0,b1,E,tri=homology_from_U(U); out.append((r,b0,b1,E))
        return out

    for sd in [902,903,904]:
        out=nerve_seed(sd)
        onset=[r for r,b0,b1,E in out if b0==1]
        print(f' seed={sd}: onset_r={onset[0] if onset else None} max_b1={max(b1 for _,_,b1,_ in out)} detail={out}')

    # ---------- 3) periodic slice S^1 homology via past-symdiff Cech nerve ----------
    print('\n=== C. Periodic slice (S^1) Cech nerve by past symmetric-difference distance ===')
    def periodic_test(seed=555):
        r=np.random.default_rng(seed); T=4.0; C=4.0; rho=80.0; N=r.poisson(rho*T*C)
        t=r.random(N)*T; x=r.random(N)*C
        # order matrix le[i,j]=True if point j <= i (j in past of i), t sorted not necessary
        dt=t[:,None]-t[None,:]; dx=np.abs(x[:,None]-x[None,:]); dxc=np.minimum(dx,C-dx)
        LE=(dt>=0)&(dt>=dxc)
        band=np.where(np.abs(t-T/2)<0.25)[0]; band=band[np.argsort(x[band])]
        # thin to 56 evenly by x
        if len(band)>56:
            pick=np.linspace(0,len(band)-1,56).round().astype(int); A=band[sorted(set(pick))]
        else: A=band
        M=len(A)
        past=[]
        for a in A:
            mask=0
            idxs=np.where(LE[a])[0]
            for j in idxs: mask|=(1<<int(j))
            past.append(mask)
        D=np.zeros((M,M),dtype=int)
        for i in range(M):
            for j in range(M): D[i,j]=(past[i]^past[j]).bit_count()
        np.fill_diagonal(D,10**9); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
        print(f' N={N} slice_sample={M} median_nn_symdiff={d1}')
        for f in [0.7,0.9,1.1,1.3,1.6,2.0,2.6,3.4,5.0]:
            R=f*d1; U=[]
            for i in range(M):
                mask=0
                for j in range(M):
                    if D[i,j]<=R: mask|=(1<<j)
                U.append(mask)
            b0,b1,E,tri=homology_from_U(U)
            print(f'  R/d1={f:.1f} R={R:.0f}: b0={b0} b1={b1} E={E} triangles={tri}')
    periodic_test()

    # ---------- 4) larger 3D estimators + log-corrected fit ----------
    print('\n=== D. Larger 3D runs + log correction ===')
    def gen3(T,rho3,seed):
        r=np.random.default_rng(seed); V=np.pi*T**3/12; Nt=int(round(rho3*V)); pts=[]; got=0
        while got<Nt:
            m=8192; t=r.random(m)*T; xx=(r.random(m)-0.5)*T; yy=(r.random(m)-0.5)*T
            keep=np.sqrt(xx*xx+yy*yy)<=np.minimum(t,T-t); block=np.column_stack([t[keep],xx[keep],yy[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def chain_rel_3d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
        for i in range(N):
            if i==0: Larr[i]=1; continue
            dt=t[i]-t[:i]; dd=np.sqrt(np.sum((X[:i]-X[i])**2,axis=1)); m=dt>=dd
            rel+=int(np.sum(m)); Larr[i]=(np.max(Larr[:i][m])+1) if np.any(m) else 1
        return int(Larr.max()),rel/(N*(N-1)/2)

    rows=[]
    for idx,T in enumerate([3.0,4.0,5.0,6.0,7.0]):
        P,N=gen3(T,150.0,2200+idx); Lc,frac=chain_rel_3d(P); rows.append((T,N,Lc,frac))
        print(f' T={T} N={N} longest={Lc} L/N^(1/3)={Lc/N**(1/3):.3f} L/[N^(1/3)(lnN)^(2/3)]={Lc/(N**(1/3)*(np.log(N))**(2/3)):.3f} frac={frac:.4f}')
    Ns=np.array([r[1] for r in rows],float); Lcs=np.array([r[2] for r in rows],float)
    beta=np.polyfit(np.log(Ns),np.log(Lcs),1)[0]
    alpha=np.polyfit(np.log(np.log(Ns)),np.log(Lcs)-np.log(Ns)/3,1)[0]
    print(f' pure-power fit: slope={beta:.3f} -> d={1/beta:.3f}')
    print(f' fixed 1/3 power + log correction: alpha={alpha:.3f} (compare 2/3)')
    print(f' comparable fraction mean={np.mean([r[3] for r in rows]):.4f} +- {np.std([r[3] for r in rows]):.4f}')

# ===== phase30_xxz.py =====
if False:  # archived verbatim: phase30_xxz.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh

    def build_H(N,Delta):
        dim=1<<N; s=np.arange(dim)
        diag=np.zeros(dim)
        rows=[]; cols=[]; data=[]
        for j in range(N-1):
            bj=(s>>(N-1-j))&1; bj1=(s>>(N-2-j))&1
            szj=2*bj-1; szj1=2*bj1-1
            diag += (Delta/4.0)*(szj*szj1)
            unlike=bj!=bj1
            src=s[unlike]
            dst=src ^ ((1<<(N-1-j))|(1<<(N-2-j)))
            rows.append(src); cols.append(dst); data.append(np.full(len(src),0.5))
        rows=np.concatenate(rows); cols=np.concatenate(cols); data=np.concatenate(data)
        H=sp.csr_matrix((data,(rows,cols)),shape=(dim,dim))
        H=H+sp.diags(diag)
        return H

    def entropy_profile(psi,N):
        out=[]
        for L in range(1,N):
            Psi=psi.reshape(1<<L,1<<(N-L))
            sv=np.linalg.svd(Psi,compute_uv=False); p=sv*sv; p=p[p>1e-15]
            out.append(float(-np.sum(p*np.log(p))))
        return np.array(out)

    def interval_weight(K,L,center,Rad):
        # fraction of ||K||_F^2 supported (as Pauli strings) within interval [c-Rad,c+Rad]
        a=max(0,center-Rad); b=min(L-1,center+Rad); I=set(range(a,b+1))
        T=K.reshape([2]*L+[2]*L)
        perm=[]
        for kk in range(L): perm += [kk, L+kk]
        T=np.transpose(T,perm)
        for k in range(L-1,-1,-1):
            if k not in I:
                T=np.trace(T,axis1=2*k,axis2=2*k+1)
        dcomp=2**(L-len(I))
        pnorm2=np.linalg.norm(T)**2/dcomp
        return float(pnorm2/np.linalg.norm(K)**2)

    N=18
    for Delta in [0.0,0.5,1.0]:
        H=build_H(N,Delta)
        vals,vecs=eigsh(H,k=2,which='SA',tol=1e-10,maxiter=5000)
        order=np.argsort(vals); E0=float(vals[order[0]]); gap=float(vals[order[1]]-vals[order[0]])
        psi=vecs[:,order[0]]
        S=entropy_profile(psi,N)
        Ls=np.arange(1,N)
        chord=(2*N/np.pi)*np.sin(np.pi*Ls/N)
        sel=(Ls>=2)&(Ls<=N-2)
        cfit=np.polyfit(np.log(chord[sel]),S[sel],1)[0]*6
        cpar=[]
        for par in [0,1]:
            selp=sel&(Ls%2==par); cpar.append(float(np.polyfit(np.log(chord[selp]),S[selp],1)[0]*6))
        # modular Hamiltonian for half subsystem L=9
        Lsub=9; Psi=psi.reshape(1<<Lsub,1<<(N-Lsub)); rho=Psi@Psi.conj().T
        ev,V=np.linalg.eigh(rho); ev=np.clip(ev,1e-14,1)
        Km=V@np.diag(-np.log(ev))@V.conj().T; Km=np.real_if_close(Km).real
        center=Lsub//2
        Km_c=Km-(np.trace(Km)/Km.shape[0])*np.eye(Km.shape[0])
        weights=[interval_weight(Km_c,Lsub,center,R) for R in [0,1,2,3,4]]
        print(f'Delta={Delta}: E0={E0:.4f} gap={gap:.4f} gap*N/pi={gap*N/np.pi:.3f} c_fit={cfit:.3f} c_even/odd={cpar[0]:.3f}/{cpar[1]:.3f}')
        print(f'  S(L=2..{N-1})={np.round(S,3)}')
        print(f'  K locality weights by halfwidth R=0..4: {[round(w,3) for w in weights]}')

# ===== phase31_check.py =====
if False:  # archived verbatim: phase31_check.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase30_xxz.py')).read().split("\nN=18")[0])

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

# ===== phase32_cfit.py =====
if False:  # archived verbatim: phase32_cfit.py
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

# ===== phase33_xxzflow.py =====
if False:  # archived verbatim: phase33_xxzflow.py
    import numpy as np
    from pathlib import Path
    from scipy.sparse.linalg import eigsh
    exec(open(Path(r'D:\Projects\PHYSICS\Entanglement\phase30_xxz.py')).read().split("\nN=18")[0])

    N=18; Lsub=9; center=4
    dim=1<<Lsub
    idx=np.arange(dim); bit4=(idx>>(Lsub-1-center))&1
    Sz4=np.diag(np.where(bit4==1,0.5,-0.5)).astype(float)
    for Delta in [0.0,0.5,1.0]:
        H=build_H(N,Delta)
        vals,vecs=eigsh(H,k=1,which='SA',tol=1e-10,maxiter=5000)
        psi=vecs[:,0]
        Psi=psi.reshape(1<<Lsub,1<<(N-Lsub)); rho=Psi@Psi.conj().T
        ev,V=np.linalg.eigh(rho); ev=np.clip(ev,1e-14,1)
        Km=V@np.diag(-np.log(ev))@V.conj().T; Km=np.real_if_close(Km).real
        keval,Vk=np.linalg.eigh(Km)
        Oe=Vk.T@Sz4@Vk
        phase=np.exp(1j*np.outer(keval,-keval))  # placeholder overwritten per tau below
        print(f'Delta={Delta}: tau -> weights within R=0..4')
        for tau in [0.0,0.25,0.5,1.0,2.0,4.0]:
            if tau==0:
                Ot=Sz4.astype(complex)
            else:
                M=Oe*np.exp(1j*tau*(keval[:,None]-keval[None,:]))
                Ot=Vk@M@Vk.T
            ws=[round(float(interval_weight(Ot,Lsub,center,R)),3) for R in [0,1,2,3,4]]
            print(f'  tau={tau:.2f}: {ws}')

# ===== phase34_layers.py =====
if False:  # archived verbatim: phase34_layers.py
    import numpy as np

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25; nl=int(H.max())+1; kmid=nl//2
    print(f'N={N} ell={ell:.3f} hmax={nl} kmid={kmid}')
    for lev in [kmid-1,kmid,kmid+1]:
        tt=t[H==lev]
        print(f' layer {lev}: n={len(tt)} t_mean={tt.mean():.3f} t_std={tt.std():.3f} t_std/ell={tt.std()/ell:.3f} t_range=({tt.min():.2f},{tt.max():.2f})')
    # height-1 link separation stats (all links between kmid-1->kmid and kmid->kmid+1, spatial<=4ell, comparable)
    d0=np.minimum(X,C-X)
    dt_list=[]; dsp_list=[]; dtau_list=[]
    for lev in [kmid-1,kmid]:
        A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
        dx=np.abs(X[B][None,:,:]-X[A][:,None,:]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dt=t[B][None,:]-t[A][:,None]
        m=(dsp<=4*ell)&(dt>=dsp); ii,jj=np.where(m)
        for a,b in zip(A[ii],B[jj]):
            dt_list.append(t[b]-t[a]); dsp_list.append(dsp[a if False else list(A).index(a) if False else 0,0] if False else np.sqrt(np.sum((np.minimum(np.abs(X[b]-X[a]),C-np.abs(X[b]-X[a])))**2)))
            dtau_list.append(np.sqrt(max((t[b]-t[a])**2-dsp_list[-1]**2,0.0)))
    dt_arr=np.array(dt_list); dsp_arr=np.array(dsp_list); dtau_arr=np.array(dtau_list)
    print(f'links={len(dt_arr)}')
    print(f' dt/ell: mean={np.mean(dt_arr)/ell:.3f} median={np.median(dt_arr)/ell:.3f} p90={np.percentile(dt_arr,90)/ell:.3f} max={np.max(dt_arr)/ell:.3f}')
    print(f' dsp/ell: mean={np.mean(dsp_arr)/ell:.3f} median={np.median(dsp_arr)/ell:.3f} p90={np.percentile(dsp_arr,90)/ell:.3f}')
    print(f' dtau/ell: mean={np.mean(dtau_arr)/ell:.3f} median={np.median(dtau_arr)/ell:.3f}')

# ===== phase35_heightfluct.py =====
if False:  # archived verbatim: phase35_heightfluct.py
    import numpy as np

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    slope,intercept=np.polyfit(t,H,1)
    res=H-(slope*t+intercept)
    print(f'N={N} ell={ell:.3f} slope dh/dt={slope:.3f} (kappa*rho^1/4={slope/rho**0.25:.3f}) intercept={intercept:.3f}')
    print(f'residual std overall={res.std():.3f} height units')
    for lo in range(0,12,2):
        m=(t>=lo)&(t<lo+2)
        print(f' t in [{lo},{lo+2}): std={res[m].std():.3f} mean={res[m].mean():.3f} n={np.sum(m)}')
    # spatial correlation of residuals for nearby pairs (sample pairs within same t-bin)
    rng=np.random.default_rng(1); pairs=[]
    idx=np.arange(N)
    for _ in range(4000):
        i=rng.integers(0,N); j=rng.integers(0,N)
        if i==j: continue
        dx=np.abs(X[i]-X[j]); dx=np.minimum(dx,C-dx); d=np.linalg.norm(dx)
        if d<2*ell and abs(t[i]-t[j])<ell:
            pairs.append((res[i],res[j]))
    pairs=np.array(pairs)
    print(f'nearby pairs={len(pairs)} corr(res_i,res_j)={np.corrcoef(pairs[:,0],pairs[:,1])[0,1]:.3f}' if len(pairs)>10 else 'too few pairs')
    # layer t-width implied: t std at fixed h ~ res_std/slope
    print(f'implied t-std at fixed h = {res.std()/slope:.3f} abs = {res.std()/slope/ell:.3f} ell')

# ===== phase36_palm.py =====
if False:  # archived verbatim: phase36_palm.py
    import numpy as np
    from scipy.stats import norm

    rng=np.random.default_rng(123)
    NS=2000000
    kappa=1.35; sigma=0.60

    def estimate(model,Tmax):
        tot=0.0; cnt=0
        for _ in range(10):
            n=NS//10
            dt=rng.random(n)*Tmax
            # uniform in ball radius dt: radius = dt*u^(1/3), random direction
            u=rng.random(n); rad=dt*u**(1/3)
            # random unit vectors
            z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
            dxvec=z*rad[:,None]
            dsp=rad; dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0))
            if model=='flat':
                mu=kappa*dt
            else:
                mu=kappa*dtau
            s=np.sqrt(2)*sigma
            P=norm.cdf((1.5-mu)/s)-norm.cdf((0.5-mu)/s)
            void=np.exp(-np.pi*dtau**4/24.0)
            vol=(4*np.pi/3)*dt**3
            vals=Tmax*vol*np.abs(dxvec[:,0])*P*void
            tot+=vals.sum(); cnt+=n
        return tot/cnt

    for model,Tmax in [('flat',6.0),('diamond',10.0)]:
        est=estimate(model,Tmax)
        print(f'{model}: Palm integral estimate C1 = {est:.3f} (measured: flat~1.42, diamond~2.0)')

# ===== phase37_palm_diamond.py =====
if False:  # archived verbatim: phase37_palm_diamond.py
    import numpy as np
    from scipy.stats import norm

    # ell=1 units, rho=1. Diamond T=18.4 (T9 physical / ell=0.489). Mid shells tau in [8.5,9.5] and [9.5,10.5].
    T=18.4
    def sample_shell(tau_lo,tau_hi,n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; t=rng.random(m)*T; xyz=(rng.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            P=np.column_stack([t[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(P[:,0]**2-np.sum(P[:,1:]**2,axis=1),0.0))
            sel=(tau>=tau_lo)&(tau<tau_hi)
            pts.append(P[sel])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(4242)
    Ppts=sample_shell(8.5,9.5,1500,rng)
    Qpts=sample_shell(9.5,10.5,1500,rng)
    V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    kappa=1.35; sigma=0.60; s=np.sqrt(2)*sigma
    rball=4.91; area=4*np.pi*rball**2
    total=0.0; cnt=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; tP=tauP[i0:i0+250]; rP=radP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]
        dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau2=dt*dt-dsp*dsp
        comp=dtau2>=0
        dtau=np.sqrt(np.maximum(dtau2,0.0))
        dtau_vert=tauQ[None,:]-tP[:,None]
        mu=kappa*dtau_vert
        Ph=norm.cdf((1.5-mu)/s)-norm.cdf((0.5-mu)/s)
        void=np.exp(-np.pi*dtau**4/24.0)
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(comp,Ph*void*cross,0.0)
        total+=w.sum(); cnt+=w.size
    mean_w=total/cnt
    C1_total=(V1*V2/area)*mean_w
    print(f'shell volumes V1={V1:.1f} V2={V2:.1f} pair_mean_weight={mean_w:.5f}')
    print(f'Palm estimate total (2 interfaces) C1={C1_total:.3f}; per interface={C1_total/2:.3f}')
    print(f'measured direct counting: per interface ~1.93 (total ~3.86) at r/ell=4.91')

# ===== phase38_heightcorr.py =====
if False:  # archived verbatim: phase38_heightcorr.py
    import numpy as np
    from scipy.stats import norm

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    slope,intercept=np.polyfit(t,H,1); res=H-(slope*t+intercept)
    kappa=slope/(rho**0.25)
    print(f'ell={ell:.3f} slope={slope:.3f} kappa={kappa:.3f} resid_std={res.std():.3f}')

    # residual correlation vs spatial separation in narrow t slice
    sl=np.where(np.abs(t-6.0)<0.1)[0]
    Xs=X[sl]; rs=res[sl]
    dx=np.abs(Xs[:,None,:]-Xs[None,:,:]); dx=np.minimum(dx,C-dx); D=np.sqrt(np.sum(dx*dx,axis=2))
    iu=np.triu_indices(len(sl),k=1); d=D[iu]/ell; prod=rs[iu[0]]*rs[iu[1]]; var=np.var(rs)
    print(f'slice points={len(sl)} resid_var={var:.3f}')
    for lo,hi in [(0,1),(1,2),(2,3),(3,5),(5,8),(8,20)]:
        m=(d>=lo)&(d<hi)
        if np.sum(m)>20: print(f' sep/ell [{lo},{hi}): pairs={np.sum(m)} corr={np.mean(prod[m])/var:.3f}')

    # empirical P(dh=1 | comparable, dtau bin) in mid slab
    slab=np.where((t>=5.0)&(t<7.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]
    bins=[(0.0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.0),(2.0,3.0)]
    counts=np.zeros(len(bins)); ones=np.zeros(len(bins)); dhsum=np.zeros(len(bins))
    sigma=0.60
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        m=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(m): continue
        dtau=np.sqrt(np.maximum(dt[m]**2-dsp[m]**2,0.0))/ell; dh=(Hs[i+1:]-Hs[i])[m]
        for bi,(lo,hi) in enumerate(bins):
            sel=(dtau>=lo)&(dtau<hi); counts[bi]+=np.sum(sel); ones[bi]+=np.sum(dh[sel]==1); dhsum[bi]+=np.sum(dh[sel])
    print('dtau/ell bin: count, mean_dh, frac_dh1, Gaussian_model_P')
    for bi,(lo,hi) in enumerate(bins):
        mid=(lo+hi)/2; mu=kappa*mid; s=np.sqrt(2)*sigma
        Pg=norm.cdf((1.5-mu)/s)-norm.cdf((0.5-mu)/s)
        print(f' [{lo},{hi}): n={int(counts[bi])} mean_dh={dhsum[bi]/max(counts[bi],1):.3f} frac1={ones[bi]/max(counts[bi],1):.3f} gauss={Pg:.3f}')

# ===== phase39_palm_empirical.py =====
if False:  # archived verbatim: phase39_palm_empirical.py
    import numpy as np

    # empirical P(dh=1 | comparable, dtau/ell bin) from Phase 38 (flat box)
    centers=np.array([0.25,0.75,1.25,1.75,2.5]); vals=np.array([0.435,0.308,0.127,0.031,0.0])
    def Pemp(dtau):
        return np.interp(dtau,centers,vals,left=vals[0],right=0.0)

    print('=== Flat Palm integral with empirical P(dh=1|dtau), no void factor ===')
    rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; tot=0.0; cnt=0
    for _ in range(10):
        n=NS//10
        dt=rng.random(n)*Tmax
        u=rng.random(n); rad=dt*u**(1/3)
        z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
        dxvec=z*rad[:,None]
        dtau=np.sqrt(np.maximum(dt*dt-rad*rad,0.0))
        vol=(4*np.pi/3)*dt**3
        tot+=np.sum(Tmax*vol*np.abs(dxvec[:,0])*Pemp(dtau)); cnt+=n
    print(f' flat C1 estimate = {tot/cnt:.3f} (measured direct ~1.42)')

    print('\n=== Diamond shell Palm with empirical P(dh=1|dtau_pq), no void/Gaussian ===')
    T=18.4
    def sample_shell(tau_lo,tau_hi,n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; t=rng.random(m)*T; xyz=(rng.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            P=np.column_stack([t[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(P[:,0]**2-np.sum(P[:,1:]**2,axis=1),0.0))
            pts.append(P[(tau>=tau_lo)&(tau<tau_hi)])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(4242)
    Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
    V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2; total=0.0; cnt=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]
        dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau2=dt*dt-dsp*dsp
        comp=dtau2>=0; dtau=np.sqrt(np.maximum(dtau2,0.0))
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(comp,Pemp(dtau)*cross,0.0)
        total+=w.sum(); cnt+=w.size
    mean_w=total/cnt; Ctot=(V1*V2/area)*mean_w
    print(f' shell volumes V1={V1:.1f} V2={V2:.1f} mean_w={mean_w:.6f}')
    print(f' diamond Palm C1 total={Ctot:.3f} per interface={Ctot/2:.3f} (measured direct ~1.93/interface)')

# ===== phase3_4d_multi.py =====
if False:  # archived verbatim: phase3_4d_multi.py
    import numpy as np

    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=8192; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def chain_rel_4d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
        for i in range(N):
            if i==0: Larr[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            c=np.count_nonzero(m); rel+=int(c); Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
        return int(Larr.max()), rel/(N*(N-1)/2)

    rho=70.0
    for T in [3.0,4.0,5.0,6.0]:
        Ls=[]; fr=[]
        for sd in range(4300,4305):
            P,N=gen4(T,rho,sd+int(T*100)); Lc,f=chain_rel_4d(P); Ls.append(Lc); fr.append(f)
        Ls=np.array(Ls,float); fr=np.array(fr)
        print(f'T={T} N~{N} longest mean={Ls.mean():.2f} +- {Ls.std(ddof=1):.2f} values={Ls.astype(int)} Lmean/N^1/4={Ls.mean()/N**0.25:.3f} frac={fr.mean():.4f}+-{fr.std(ddof=1):.4f}')
    print('saved means manually for fit in analysis')

# ===== phase3_all.py =====
if False:  # archived verbatim: phase3_all.py
    import numpy as np

    print('=== A. 4D dimension estimators ===')
    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=8192; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t)
            keep=rad2<=lim*lim; block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def chain_rel_4d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
        for i in range(N):
            if i==0: Larr[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            c=np.count_nonzero(m); rel+=int(c)
            Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
        return int(Larr.max()), rel/(N*(N-1)/2)

    rho4=70.0; rows=[]
    for idx,T in enumerate([2.5,3.0,4.0,5.0,6.0]):
        P,N=gen4(T,rho4,3300+idx); Lc,frac=chain_rel_4d(P); rows.append((T,N,Lc,frac))
        print(f' T={T} N={N} longest={Lc} L/N^(1/4)={Lc/N**0.25:.3f} comparable_frac={frac:.4f}')
    Ns=np.array([r[1] for r in rows],float); Lcs=np.array([r[2] for r in rows],float)
    beta=np.polyfit(np.log(Ns),np.log(Lcs),1)[0]
    alpha=np.polyfit(np.log(np.log(Ns)),np.log(Lcs)-0.25*np.log(Ns),1)[0]
    print(f' pure-power slope={beta:.3f} -> d_chain={1/beta:.3f} (expect 4)')
    print(f' fixed 1/4 + log correction alpha={alpha:.3f}')
    print(f' comparable fraction mean={np.mean([r[3] for r in rows]):.4f} +- {np.std([r[3] for r in rows]):.4f}')

    print('\n=== B. Free-fermion (XX) interval modular Hamiltonian ===')
    N=220; L=120; start=50
    H1=np.zeros((N,N))
    for i in range(N-1): H1[i,i+1]=H1[i+1,i]=-1.0
    evals,evecs=np.linalg.eigh(H1)
    occ=evecs[:,:N//2]  # half filling, real
    C=occ@occ.T  # C_ij = <c_i^dag c_j> (real symmetric convention)
    Aidx=np.arange(start,start+L); CA=C[np.ix_(Aidx,Aidx)]
    nu,V=np.linalg.eigh(CA); nu_c=np.clip(nu,1e-12,1-1e-12)
    K=V@np.diag(np.log((1-nu_c)/nu_c))@V.T
    diag=np.diag(K); off1=np.array([K[j,j+1] for j in range(L-1)])
    print(f' N={N} interval L={L}; diag(K): mean={np.mean(diag):.4f} maxabs={np.max(np.abs(diag)):.4f}')
    print(f' nearest-neighbour hopping coeff t_j=K[j,j+1]: center={off1[L//2-1]:.3f}, near-edge(j=2)={off1[2]:.3f}, maxabs={np.max(np.abs(off1)):.3f}')
    for d in [1,2,3,4,6,10]:
        vals=np.array([K[j,j+d] for j in range(L-d)])
        print(f'  distance d={d}: maxabs={np.max(np.abs(vals)):.4f} rms={np.sqrt(np.mean(vals**2)):.4f}')
    # CFT boost-weight profile for interval (beta(x)=pi(R^2-x^2)/R), bonds at midpoints
    R=(L+1)/2; xs=np.arange(L)-(L-1)/2; beta_site=np.pi*(R*R-xs*xs)/R; beta_bond=(beta_site[:-1]+beta_site[1:])/2
    # fit off1 ~= -s * beta_bond  (hopping energy density coefficient)
    s=float(-np.sum(off1*beta_bond)/np.sum(beta_bond*beta_bond))
    pred=-s*beta_bond; resid=np.sqrt(np.mean((off1-pred)**2))/np.sqrt(np.mean(off1**2))
    print(f' profile fit t_j ~ -s*beta_j: s={s:.4f}, relative RMS residual={resid:.3f}')
    print(f' beta(center bond)={beta_bond[L//2-1]:.2f}, beta(near edge bond j=2)={beta_bond[2]:.2f}; ratio t_center/t_edge2={off1[L//2-1]/off1[2]:.2f} vs beta ratio={beta_bond[L//2-1]/beta_bond[2]:.2f}')
    # Fermi velocity of XX chain: eps(k)=-2cos k, v=2 sin k, kF=pi/2
    print(f' XX dispersion eps(k)=-2cos(k): v_F=2*sin(pi/2)=2.000 (lattice units)')

    print('\n=== C. 2D square-lattice free scalar: IR velocity isotropy ===')
    m=0.3
    for deg in [0,30,45,60,90]:
        th=np.deg2rad(deg); vals=[]
        for k in [0.05,0.1,0.2]:
            kx=k*np.cos(th); ky=k*np.sin(th)
            w2=m*m+4*np.sin(kx/2)**2+4*np.sin(ky/2)**2
            vals.append(np.sqrt(max(w2-m*m,0))/k)
        print(f' theta={deg:2d} deg: v(k=0.05,0.1,0.2) = {vals[0]:.5f}, {vals[1]:.5f}, {vals[2]:.5f}')

# ===== phase3_xx2.py =====
if False:  # archived verbatim: phase3_xx2.py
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

# ===== phase40_diamondcorr.py =====
if False:  # archived verbatim: phase40_diamondcorr.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(r'D:\Projects\PHYSICS\Entanglement\phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]
    tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slope,intercept=np.polyfit(tau/ell,H,1); res=H-(slope*(tau/ell)+intercept)
    print(f'N={N} ell={ell:.3f} kappa={slope:.3f} intercept={intercept:.3f} resid_std={res.std():.3f}')

    sl=np.where((tau/ell>=8.5)&(tau/ell<9.5))[0]
    Xs=X[sl]; rs=res[sl]
    D=np.sqrt(np.sum((Xs[:,None,:]-Xs[None,:,:])**2,axis=2))
    iu=np.triu_indices(len(sl),k=1); d=D[iu]/ell; prod=rs[iu[0]]*rs[iu[1]]; var=np.var(rs)
    print(f'shell points={len(sl)} resid_var={var:.3f}')
    for lo,hi in [(0,1),(1,2),(2,3),(3,5),(5,8),(8,20)]:
        m=(d>=lo)&(d<hi)
        if np.sum(m)>20: print(f' sep/ell [{lo},{hi}): pairs={np.sum(m)} corr={np.mean(prod[m])/var:.3f}')

    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
    bins=[(0.0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.0),(2.0,3.0)]
    counts=np.zeros(len(bins)); ones=np.zeros(len(bins)); dhsum=np.zeros(len(bins)); dtauvert=np.zeros(len(bins))
    for i in range(len(slab)):
        dx=Xs[i+1:]-Xs[i]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        m=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(m): continue
        dtau=np.sqrt(np.maximum(dt[m]**2-dsp[m]**2,0.0))/ell; dh=(Hs[i+1:]-Hs[i])[m]; dv=(taus[i+1:]-taus[i])[m]/ell
        for bi,(lo,hi) in enumerate(bins):
            sel=(dtau>=lo)&(dtau<hi); counts[bi]+=np.sum(sel); ones[bi]+=np.sum(dh[sel]==1); dhsum[bi]+=np.sum(dh[sel]); dtauvert[bi]+=np.sum(dv[sel])
    print('dtau_pq/ell bin: count, mean_dh, frac1, mean_dtau_vertex/ell')
    for bi,(lo,hi) in enumerate(bins):
        c=max(counts[bi],1); print(f' [{lo},{hi}): n={int(counts[bi])} mean_dh={dhsum[bi]/c:.3f} frac1={ones[bi]/c:.3f} mean_dtau_vert={dtauvert[bi]/c:.3f}')

# ===== phase41_palm_vertex.py =====
if False:  # archived verbatim: phase41_palm_vertex.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    # --- empirical P(dh=1 | comparable, dtau_vertex) in diamond slab ---
    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
    bins=[(0.0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.0),(2.0,2.5),(2.5,3.0),(3.0,4.0)]
    counts=np.zeros(len(bins)); ones=np.zeros(len(bins)); dhsum=np.zeros(len(bins))
    for i in range(len(slab)):
        dx=Xs[i+1:]-Xs[i]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        m=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(m): continue
        dv=(taus[i+1:]-taus[i])[m]/ell; dh=(Hs[i+1:]-Hs[i])[m]
        for bi,(lo,hi) in enumerate(bins):
            sel=(dv>=lo)&(dv<hi); counts[bi]+=np.sum(sel); ones[bi]+=np.sum(dh[sel]==1); dhsum[bi]+=np.sum(dh[sel])
    centers=np.array([(lo+hi)/2 for lo,hi in bins]); fracs=ones/np.maximum(counts,1)
    print('dtau_vertex/ell bin: count, mean_dh, frac1')
    for bi,(lo,hi) in enumerate(bins):
        print(f' [{lo},{hi}): n={int(counts[bi])} mean_dh={dhsum[bi]/max(counts[bi],1):.3f} frac1={fracs[bi]:.3f}')
    def Pemp(dv):
        return np.interp(dv,centers,fracs,left=fracs[0],right=0.0)

    # --- Palm shell Monte Carlo with empirical P(dh=1|dtau_vertex), no void factor ---
    Tt=18.4
    def sample_shell(tau_lo,tau_hi,n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt-tt); keep=rad2<=lim*lim
            PP=np.column_stack([tt[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(4242)
    Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
    V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2; total=0.0; cnt=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); comp=(dt*dt)>=dsp*dsp
        dv=tauQ[None,:]-tP[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(comp,Pemp(dv)*cross,0.0)
        total+=w.sum(); cnt+=w.size
    mean_w=total/cnt; Ctot=(V1*V2/area)*mean_w
    print(f'Palm empirical: mean_w={mean_w:.6f} C1_total={Ctot:.3f} per_interface={Ctot/2:.3f} (measured direct ~1.93/interface)')

# ===== phase42_palm_joint.py =====
if False:  # archived verbatim: phase42_palm_joint.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    # --- empirical joint P(dh=1 | dtau_vertex, |dx|, dtau_pq) from diamond slab pairs ---
    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
    VB=[0,0.75,1.25,1.75,2.5,np.inf]; XB=[0,1,2,3,4.0001]; TB=[0,0.75,1.25,2.0,np.inf]
    nv,nx,nt=len(VB)-1,len(XB)-1,len(TB)-1
    cnt=np.zeros((nv,nx,nt)); one=np.zeros((nv,nx,nt))
    for i in range(len(slab)):
        dx=Xs[i+1:]-Xs[i]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        m=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(m): continue
        dv=((taus[i+1:]-taus[i])[m]/ell); dxx=dsp[m]/ell; dtau=np.sqrt(np.maximum(dt[m]**2-dsp[m]**2,0.0))/ell; dh=(Hs[i+1:]-Hs[i])[m]
        iv=np.digitize(dv,VB)-1; ix=np.digitize(dxx,XB)-1; it=np.digitize(dtau,TB)-1
        for a,b,c,d in zip(iv,ix,it,dh):
            cnt[a,b,c]+=1
            if d==1: one[a,b,c]+=1
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    # marginal fallback by (v,x)
    cnt_vx=cnt.sum(axis=2); one_vx=one.sum(axis=2); frac_vx=np.where(cnt_vx>0,one_vx/np.maximum(cnt_vx,1),0.0)
    print('joint table counts total pairs:',int(cnt.sum()))
    print('frac1 by (dtau_vertex bin, |dx| bin) marginal over dtau_pq:')
    print(np.round(frac_vx,3))

    def Pjoint(dv,dx_,dtau):
        iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        c=cnt[iv,ix,it]; f=frac[iv,ix,it]
        return np.where(c>=20,f,frac_vx[iv,ix])

    # --- Palm shell Monte Carlo with joint P ---
    Tt=18.4
    def sample_shell(tau_lo,tau_hi,n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt-tt); keep=rad2<=lim*lim
            PP=np.column_stack([tt[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(4242)
    Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
    V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2; total=0.0; cntp=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau2=dt*dt-dsp*dsp; comp=dtau2>=0
        dtau=np.sqrt(np.maximum(dtau2,0.0)); dv=tauQ[None,:]-tP[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(comp&(dsp<=4.0),Pjoint(dv,dsp,dtau)*cross,0.0)
        total+=w.sum(); cntp+=w.size
    mean_w=total/cntp; Ctot=(V1*V2/area)*mean_w
    print(f'Palm joint: mean_w={mean_w:.6f} C1_total={Ctot:.3f} per_interface={Ctot/2:.3f} (measured direct ~1.93/interface)')

# ===== phase43_bias.py =====
if False:  # archived verbatim: phase43_bias.py
    import numpy as np
    from pathlib import Path
    from scipy.spatial import cKDTree
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slope,intercept=np.polyfit(tau/ell,H,1); kappa=slope
    print(f'kappa={kappa:.3f} ell={ell:.3f} hmax={H.max()}')
    nl=int(H.max())+1; kmid=nl//2

    def partners(A,B):
        treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=4*ell)
        counts=[]
        for ii,p in enumerate(A):
            c=0
            for jj in pairs[ii]:
                q=B[jj]
                if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2): c+=1
            counts.append(c)
        return np.array(counts)

    for lev in [kmid-1,kmid]:
        A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
        cnt=partners(A,B)
        print(f'interface {lev}->{lev+1}: |A|={len(A)} |B|={len(B)} mean partners/p={cnt.mean():.3f} median={np.median(cnt):.1f} frac_zero={np.mean(cnt==0):.3f}')

    # random tau-shell comparison: sample q uniform in diamond with tau in B's tau range
    def sample_shell(tau_lo,tau_hi,n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt=rng.random(m)*T; xyz=(rng.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,T-tt); keep=rad2<=lim*lim
            PP=np.column_stack([tt[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(7)
    for lev in [kmid-1,kmid]:
        A=np.where(H==lev)[0]
        # tau range corresponding to height lev+1: tau/ell in [(lev+0.5)/kappa,(lev+1.5)/kappa] (invert h~kappa*tau/ell+intercept approx use quantiles of actual B tau)
        B=np.where(H==lev+1)[0]; tauB=tau[B]/ell
        lo,hi=np.percentile(tauB,1),np.percentile(tauB,99)
        Q=sample_shell(lo*ell,hi*ell,len(B),rng)
        treeQ=cKDTree(Q[:,1:]); pairs=treeQ.query_ball_point(X[A],r=4*ell)
        cnt=[]
        for ii,p in enumerate(A):
            c=0
            for jj in pairs[ii]:
                q=Q[jj]
                if (q[0]-t[p])**2 >= np.sum((q[1:]-X[p])**2): c+=1
            cnt.append(c)
        cnt=np.array(cnt)
        print(f'interface {lev}->{lev+1} random-shell q: mean partners/p={cnt.mean():.3f} median={np.median(cnt):.1f} frac_zero={np.mean(cnt==0):.3f} (tau range {lo:.2f}-{hi:.2f} ell)')

# ===== phase44_palm_debug.py =====
if False:  # archived verbatim: phase44_palm_debug.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    # empirical joint table (same as phase42)
    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
    VB=[0,0.75,1.25,1.75,2.5,np.inf]; XB=[0,1,2,3,4.0001]; TB=[0,0.75,1.25,2.0,np.inf]
    nv,nx,nt=len(VB)-1,len(XB)-1,len(TB)-1
    cnt=np.zeros((nv,nx,nt)); one=np.zeros((nv,nx,nt))
    for i in range(len(slab)):
        dx=Xs[i+1:]-Xs[i]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        m=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(m): continue
        dv=((taus[i+1:]-taus[i])[m]/ell); dxx=dsp[m]/ell; dtau=np.sqrt(np.maximum(dt[m]**2-dsp[m]**2,0.0))/ell; dh=(Hs[i+1:]-Hs[i])[m]
        iv=np.digitize(dv,VB)-1; ix=np.digitize(dxx,XB)-1; it=np.digitize(dtau,TB)-1
        for a,b,c,d in zip(iv,ix,it,dh):
            cnt[a,b,c]+=1
            if d==1: one[a,b,c]+=1
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    cnt_vx=cnt.sum(axis=2); one_vx=one.sum(axis=2); frac_vx=np.where(cnt_vx>0,one_vx/np.maximum(cnt_vx,1),0.0)
    def Pjoint(dv,dx_,dtau):
        iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        c=cnt[iv,ix,it]; f=frac[iv,ix,it]
        return np.where(c>=20,f,frac_vx[iv,ix])

    # Palm shell MC with diagnostics (one interface: shells 8.5-9.5 -> 9.5-10.5)
    Tt=18.4
    def sample_shell(tau_lo,tau_hi,n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt-tt); keep=rad2<=lim*lim
            PP=np.column_stack([tt[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(4242)
    Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
    V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2
    tot_w=0.0; tot_comp=0; tot_pairs=0; sumP_comp=0.0; sum_cross_comp=0; sum_dsp_comp=0.0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0))
        comp=(dt*dt)>=dsp*dsp; dv=tauQ[None,:]-tP[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        Pm=Pjoint(dv,dsp,dtau)
        w=np.where(comp,Pm*cross,0.0)
        tot_w+=w.sum(); tot_pairs+=w.size; tot_comp+=np.sum(comp)
        sumP_comp+=np.sum(Pm[comp]); sum_cross_comp+=np.sum(cross[comp]); sum_dsp_comp+=np.sum(dsp[comp])
    print(f'comp_frac={tot_comp/tot_pairs:.6f} meanP_on_comp={sumP_comp/max(tot_comp,1):.3f} cross_frac_on_comp={sum_cross_comp/max(tot_comp,1):.3f} mean_dsp_on_comp={sum_dsp_comp/max(tot_comp,1):.3f} ell')
    C1=(V1*V2/area)*(tot_w/tot_pairs)
    print(f'C1 per interface (one shell pair) = {C1:.3f}  [no /2 division; shells are a single interface]')
    print(f'expected comparable pairs per p (physical density): {1500*(tot_comp/tot_pairs)/(1500/V2):.3f} q per p at rho=1')

# ===== phase45_cover.py =====
if False:  # archived verbatim: phase45_cover.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; rad=np.linalg.norm(Xs,axis=1); M=len(slab)
    print(f'slab points={M} ell={ell:.3f}')
    cover_pairs=[]
    for q in range(M):
        if q==0: continue
        dx=Xs[:q]-Xs[q]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[q]-ts[:q]
        preds=np.where(dt>=dsp)[0]  # ascending t
        kept=[]
        for p in preds[::-1]:
            dominated=False
            for m in kept:
                if (ts[m]-ts[p]) >= np.linalg.norm(Xs[m]-Xs[p]):
                    dominated=True; break
            if not dominated:
                kept.append(int(p)); cover_pairs.append((int(p),q))
    print(f'total cover pairs in slab={len(cover_pairs)}')
    dh=np.array([Hs[q]-Hs[p] for p,q in cover_pairs])
    vals,cnts=np.unique(dh,return_counts=True)
    print('dh distribution:',dict(zip(vals.tolist(),cnts.tolist())))
    for rb in [1.2,1.8,2.4]:
        inside=rad<=rb
        cross=[(p,q) for p,q in cover_pairs if inside[p]!=inside[q]]
        dhc=np.array([Hs[q]-Hs[p] for p,q in cross])
        v2,c2=np.unique(dhc,return_counts=True)
        area=4*np.pi*rb*rb
        print(f'r={rb}: crossing cover pairs={len(cross)} coeff_vs_area/ell2={len(cross)/(area/ell**2):.3f} dh_dist={dict(zip(v2.tolist(),c2.tolist()))}')

# ===== phase46_cover_interface.py =====
if False:  # archived verbatim: phase46_cover_interface.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; rad=np.linalg.norm(Xs,axis=1); M=len(slab)
    cover=[]
    for q in range(M):
        if q==0: continue
        dx=Xs[:q]-Xs[q]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[q]-ts[:q]
        preds=np.where(dt>=dsp)[0]
        kept=[]
        for p in preds[::-1]:
            dominated=False
            for m in kept:
                if (ts[m]-ts[p]) >= np.linalg.norm(Xs[m]-Xs[p]): dominated=True; break
            if not dominated:
                kept.append(int(p)); cover.append((int(p),q))
    print(f'slab={M} cover pairs={len(cover)}')
    rb=2.4; inside=rad<=rb; area=4*np.pi*rb*rb
    for mface in [9,10,11,12]:
        cross=[(p,q) for p,q in cover if Hs[p]<=mface<Hs[q] and inside[p]!=inside[q]]
        dh=np.array([Hs[q]-Hs[p] for p,q in cross])
        v,c=np.unique(dh,return_counts=True)
        print(f'interface h<={mface}<h: crossing={len(cross)} coeff/interface={len(cross)/(area/ell**2):.3f} dh_dist={dict(zip(v.tolist(),c.tolist()))}')

# ===== phase47_skew.py =====
if False:  # archived verbatim: phase47_skew.py
    import numpy as np
    from pathlib import Path
    from scipy import stats
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    print('=== Flat box height residuals ===')
    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    slope,intercept=np.polyfit(t,H,1); res=H-(slope*t+intercept)
    for lo,hi in [(0,12),(6,8),(4,6)]:
        m=(t>=lo)&(t<hi); rr=res[m]
        print(f' t[{lo},{hi}): n={np.sum(m)} std={rr.std():.3f} skew={stats.skew(rr):.3f} exkurt={stats.kurtosis(rr):.3f}')

    print('\n=== Diamond height residuals ===')
    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slope,intercept=np.polyfit(tau/ell,H,1); res=H-(slope*(tau/ell)+intercept)
    for lo,hi in [(7,11),(8.5,9.5)]:
        m=(tau/ell>=lo)&(tau/ell<hi); rr=res[m]
        print(f' tau/ell[{lo},{hi}): n={np.sum(m)} std={rr.std():.3f} skew={stats.skew(rr):.3f} exkurt={stats.kurtosis(rr):.3f}')
    print('reference: Gaussian skew=0 exkurt=0; Tracy-Widom GUE skew~0.22 exkurt~0.09 (2D longest-chain class)')

# ===== phase48_kpz.py =====
if False:  # archived verbatim: phase48_kpz.py
    import numpy as np
    from scipy import stats

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=12.0; N=20000
    t=r.random(N)*Tt; x=r.random(N)*C
    order=np.argsort(t); t=t[order]; x=x[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx)
        m=(t[i]-t[:i])>=dx
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C); ell=rho**-0.5
    slope,intercept=np.polyfit(t,H,1); res=H-(slope*t+intercept)
    print(f'N={N} ell={ell:.3f} slope={slope:.3f} kappa={slope/np.sqrt(rho):.3f}')
    mids=[]; stds=[]
    for lo in range(0,12,2):
        m=(t>=lo)&(t<lo+2); rr=res[m]; mids.append(lo+1); stds.append(rr.std())
        print(f' t[{lo},{lo+2}): n={np.sum(m)} std={rr.std():.3f} skew={stats.skew(rr):.3f} exkurt={stats.kurtosis(rr):.3f}')
    mids=np.array(mids,float); stds=np.array(stds)
    beta=np.polyfit(np.log(mids[1:]),np.log(stds[1:]),1)[0]
    print(f' fluctuation growth exponent (bins t>=2): beta={beta:.3f} (KPZ predicts 1/3)')

# ===== phase49_kpz_ensemble.py =====
if False:  # archived verbatim: phase49_kpz_ensemble.py
    import numpy as np
    from scipy import stats

    def top_height(T,seed,rho=25.0,W=12.0):
        r=np.random.default_rng(seed); N=r.poisson(rho*T*W)
        t=r.random(N)*T; x=(r.random(N)-0.5)*W
        order=np.argsort(t); t=t[order]; x=x[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            m=(t[i]-t[:i])>=np.abs(x[:i]-x[i])
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        m=(t>T-0.2)&(np.abs(x)<0.4)
        if not np.any(m): m=(t>T-0.5)&(np.abs(x)<0.6)
        return int(H[m].max()) if np.any(m) else 0

    Ts=[2.0,4.0,6.0,8.0,10.0,12.0]
    means=[]; stds=[]
    for T in Ts:
        vals=np.array([top_height(T,51000+int(T*10)*100+s) for s in range(30)],float)
        means.append(vals.mean()); stds.append(vals.std(ddof=1))
        print(f'T={T}: meanH={vals.mean():.2f} std={vals.std(ddof=1):.3f} skew={stats.skew(vals):.3f}')
    means=np.array(means); stds=np.array(stds); Ts=np.array(Ts)
    beta=np.polyfit(np.log(Ts[1:]),np.log(stds[1:]),1)[0]
    print(f'fluctuation exponent beta={beta:.3f} (KPZ 1/3; Gaussian 1/2; saturated 0)')
    print(f'mean slope d<H>/dT ~ {np.polyfit(Ts,means,1)[0]:.3f} per unit t (ell=0.2 -> kappa~{np.polyfit(Ts,means,1)[0]*0.2:.3f})')

# ===== phase4_all.py =====
if False:  # archived verbatim: phase4_all.py
    import numpy as np

    print('=== A. XX modular-flow geometry test (Bisognano-Wichmann trajectory) ===')
    def xx_K(N,L):
        start=(N-L)//2
        H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
        ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
        A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.T
        return K

    for (N,L) in [(800,80)]:
        K=xx_K(N,L); evals,V=np.linalg.eigh(K)
        R=L/2; xs=np.arange(L)-(L-1)/2
        j0=L//2; x0=xs[j0]
        e0=np.zeros(L); e0[j0]=1.0; coeff=V.T@e0
        print(f' N={N} L={L} R={R} start x0={x0}')
        print('  tau   <x>_lat   x_pred_cont   rms_width')
        for tau in [0,0.02,0.04,0.06,0.08,0.10,0.14,0.18,0.22,0.26,0.30]:
            psi=V@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p=p/p.sum()
            mean=float(np.sum(p*xs)); width=float(np.sqrt(np.sum(p*(xs-mean)**2)))
            pred=R*np.tanh(np.pi*tau+np.arctanh(x0/R))
            print(f'  {tau:4.2f}  {mean:9.3f}  {pred:11.3f}  {width:9.3f}')
        # kernel velocity at centre: t_d = K[j0, j0+d] (signed), v = -2 * sum_{odd d} d*t_d*sin(d*pi/2)
        print('  kernel velocity cumulative (centre row):')
        for D in [1,3,5,9,15,25,39]:
            v=0.0
            for d in range(1,D+1,2):
                if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
            print(f'   D<={D:2d}: v_mod={v:8.2f}   (continuum pi*R={np.pi*R:.2f})')
        # block-averaged bond profile vs parabolic beta
        off1=np.array([K[j,j+1] for j in range(L-1)])
        beta_site=np.pi*(R*R-xs*xs)/R; bb=(beta_site[:-1]+beta_site[1:])/2
        for b in [4,8,16]:
            nb=(L-1)//b; tb=[]; bbv=[]
            for i in range(nb):
                sl=slice(i*b,(i+1)*b); tb.append(-np.mean(off1[sl])); bbv.append(np.mean(bb[sl]))
            tb=np.array(tb); bbv=np.array(bbv); s=float(np.sum(tb*bbv)/np.sum(bbv*bbv)); pred=s*bbv
            resid=np.sqrt(np.mean((tb-pred)**2))/np.sqrt(np.mean(tb**2))
            print(f'  block b={b}: fit resid={resid:.3f}, tbar centre/edgeblock={tb[nb//2]/tb[0]:.2f} vs beta ratio={bbv[nb//2]/bbv[0]:.2f}')

    print('\n=== B. Larger-T 4D longest chain (seed-averaged) ===')
    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=8192; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def chain_rel_4d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
        for i in range(N):
            if i==0: Larr[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            c=np.count_nonzero(m); rel+=int(c); Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
        return int(Larr.max()), rel/(N*(N-1)/2)

    newpoints=[]
    for (T,rho) in [(7.0,50.0),(8.0,25.0)]:
        Ls=[]; fr=[]; Ns=[]
        for sd in [5100,5101,5102,5103]:
            P,N=gen4(T,rho,sd+int(T*100)); Lc,f=chain_rel_4d(P); Ls.append(Lc); fr.append(f); Ns.append(N)
            print(f' T={T} rho={rho} seed={sd} N={N} longest={Lc} frac={f:.4f}')
        Lm=float(np.mean(Ls)); Nm=float(np.mean(Ns)); newpoints.append((Nm,Lm))
        print(f' -> T={T}: <L>={Lm:.2f} +- {np.std(Ls,ddof=1):.2f}, <N>={Nm:.0f}, L/N^1/4={Lm/Nm**0.25:.3f}, frac={np.mean(fr):.4f}')

    prev=[(742,9.0),(2346,13.2),(5727,16.4),(11875,20.4)]
    allpts=np.array(prev+newpoints,float)
    slope,intercept=np.polyfit(np.log(allpts[:,0]),np.log(allpts[:,1]),1)
    print(f' combined fit slope={slope:.3f} -> d={1/slope:.3f}')
    for N,Lm in allpts: print(f'  N={N:.0f} <L>={Lm:.1f} L/N^1/4={Lm/N**0.25:.3f}')

# ===== phase4_wavepacket.py =====
if False:  # archived verbatim: phase4_wavepacket.py
    import numpy as np

    def xx_K(N,L):
        start=(N-L)//2
        H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
        ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
        A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.T
        return K

    N=800; L=80; K=xx_K(N,L); evals,V=np.linalg.eigh(K)
    R=L/2; xs=np.arange(L)-(L-1)/2; j0=L//2; x0=xs[j0]
    for sigma in [4.0,7.0]:
        for sgn,kF in [(+1,np.pi/2),(-1,-np.pi/2)]:
            psi0=np.exp(-(xs-x0)**2/(2*sigma*sigma))*np.exp(1j*kF*np.arange(L))
            psi0=psi0/np.linalg.norm(psi0); coeff=V.T@psi0
            print(f' sigma={sigma} kF={kF:+.3f}')
            for tau in [0,0.02,0.04,0.06,0.08,0.10,0.14]:
                psi=V@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p=p/p.sum()
                mean=float(np.sum(p*xs)); width=float(np.sqrt(np.sum(p*(xs-mean)**2)))
                pred=R*np.tanh(np.pi*tau+np.arctanh(x0/R)) * (1 if sgn>0 else -1)
                # note sign of motion depends on exp(+i tau K) convention; report magnitude comparison too
                print(f'  tau={tau:.2f} mean={mean:8.3f} pred={pred:8.3f} width={width:6.3f}')

# ===== phase50_kpz_fast.py =====
if False:  # archived verbatim: phase50_kpz_fast.py
    import numpy as np
    from scipy import stats

    def top_height_fast(T,seed,rho=25.0,W=12.0):
        r=np.random.default_rng(seed); N=r.poisson(rho*T*W)
        t=r.random(N)*T; x=(r.random(N)-0.5)*W
        u=t+x; v=t-x
        order=np.argsort(u); u=u[order]; v=v[order]; tt=t[order]; xx=x[order]
        comp={val:i for i,val in enumerate(np.unique(v))}
        size=len(comp)+2; bit=[0]*size
        def bit_query(i):
            i+=1; res=0
            while i>0:
                res=max(res,bit[i]); i-=i&-i
            return res
        def bit_update(i,val):
            i+=1
            while i<size:
                if val>bit[i]: bit[i]=val
                i+=i&-i
        H=np.empty(N,dtype=int); i=0
        while i<N:
            j=i
            while j<N and u[j]==u[i]: j+=1
            vals=[]
            for k in range(i,j):
                cur=bit_query(comp[v[k]])+1; H[k]=cur; vals.append((comp[v[k]],cur))
            for idx,val in vals: bit_update(idx,val)
            i=j
        m=(tt>T-0.2)&(np.abs(xx)<0.4)
        if not np.any(m): m=(tt>T-0.5)&(np.abs(xx)<0.6)
        return int(H[m].max()) if np.any(m) else 0

    Ts=[2.0,4.0,6.0,8.0,10.0,12.0,16.0,20.0]
    means=[]; stds=[]
    for T in Ts:
        vals=np.array([top_height_fast(T,61000+int(T*10)*1000+s) for s in range(300)],float)
        means.append(vals.mean()); stds.append(vals.std(ddof=1))
        print(f'T={T}: meanH={vals.mean():.2f} std={vals.std(ddof=1):.3f} skew={stats.skew(vals):.3f}')
    means=np.array(means); stds=np.array(stds); Ts=np.array(Ts)
    for lo in [2.0,4.0]:
        m=Ts>=lo; beta=np.polyfit(np.log(Ts[m]),np.log(stds[m]),1)[0]
        print(f'fit T>={lo}: beta={beta:.3f}')
    print(f'mean slope={np.polyfit(Ts,means,1)[0]:.3f} (kappa~{np.polyfit(Ts,means,1)[0]*0.2:.3f})')

# ===== phase51_kpz2p1.py =====
if False:  # archived verbatim: phase51_kpz2p1.py
    import numpy as np
    from scipy import stats

    def top_height_2p1(T,seed,rho=4.0,W=10.0):
        r=np.random.default_rng(seed); N=r.poisson(rho*T*W*W)
        t=r.random(N)*T; xy=(r.random((N,2))-0.5)*W
        order=np.argsort(t); t=t[order]; xy=xy[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            d=np.sqrt(np.sum((xy[:i]-xy[i])**2,axis=1)); m=(t[i]-t[:i])>=d
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        m=(t>T-0.3)&(np.linalg.norm(xy,axis=1)<0.7)
        if not np.any(m): m=(t>T-0.6)&(np.linalg.norm(xy,axis=1)<1.0)
        return int(H[m].max()) if np.any(m) else 0

    Ts=[3.0,6.0,9.0,12.0,15.0]; means=[]; stds=[]
    for T in Ts:
        vals=np.array([top_height_2p1(T,71000+int(T*10)*100+s) for s in range(25)],float)
        means.append(vals.mean()); stds.append(vals.std(ddof=1))
        print(f'T={T}: meanH={vals.mean():.2f} std={vals.std(ddof=1):.3f} skew={stats.skew(vals):.3f}')
    means=np.array(means); stds=np.array(stds); Ts=np.array(Ts)
    beta=np.polyfit(np.log(Ts[1:]),np.log(stds[1:]),1)[0]
    print(f'fluctuation exponent beta={beta:.3f}')
    print(f'mean slope={np.polyfit(Ts,means,1)[0]:.3f} (rho=4, ell={4**-0.25:.3f} -> kappa~{np.polyfit(Ts,means,1)[0]*4**-0.25:.3f})')

# ===== phase52_palm_dt.py =====
if False:  # archived verbatim: phase52_palm_dt.py
    import numpy as np

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    slab=np.where((t>=5.0)&(t<7.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]
    TB=[0,0.75,1.5,2.25,3.0,4.5]; XB=[0,1,2,3,4.0001]
    nt_,nx_=len(TB)-1,len(XB)-1
    cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        m=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(m): continue
        dtn=dt[m]/ell; dxn=dsp[m]/ell; dh=(Hs[i+1:]-Hs[i])[m]
        it=np.clip(np.digitize(dtn,TB)-1,0,nt_-1); ix=np.clip(np.digitize(dxn,XB)-1,0,nx_-1)
        for a,b,dv in zip(it,ix,dh):
            cnt[a,b]+=1
            if dv==1: one[a,b]+=1
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    print('P(dh=1 | dt/ell bin x dsp/ell bin), counts:')
    print(np.round(frac,3)); print('counts:'); print(cnt.astype(int))

    def Pemp(dt_n,x_n):
        it=np.clip(np.digitize(dt_n,TB)-1,0,nt_-1); ix=np.clip(np.digitize(x_n,XB)-1,0,nx_-1)
        return frac[it,ix]

    rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; tot=0.0; cntp=0
    for _ in range(10):
        n=NS//10
        dt=rng.random(n)*Tmax
        u=rng.random(n); rad=dt*u**(1/3)
        z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
        dxvec=z*rad[:,None]
        vol=(4*np.pi/3)*dt**3
        tot+=np.sum(Tmax*vol*np.abs(dxvec[:,0])*Pemp(dt/ell if False else dt,rad))
        cntp+=n
    # note: dt,rad here are in ell units? No: dt sampled in ell units directly (Tmax=6 ell), dxvec ell units. Pemp bins expect ell units. Integral in ell units rho=1.
    print(f'Palm(dt,dsp) estimate C1 = {tot/cntp:.3f} (measured direct flat ~1.42)')

# ===== phase53_palm_fine.py =====
if False:  # archived verbatim: phase53_palm_fine.py
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    slab=np.where((t>=5.0)&(t<7.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]
    TB=np.array([0,0.5,1.0,1.5,2.0,2.5,3.0,4.0]); XB=np.array([0,0.5,1.0,1.5,2.0,3.0,4.0001])
    nt_,nx_=len(TB)-1,len(XB)-1
    cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        m=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(m): continue
        dtn=dt[m]/ell; dxn=dsp[m]/ell; dh=(Hs[i+1:]-Hs[i])[m]
        it=np.clip(np.digitize(dtn,TB)-1,0,nt_-1); ix=np.clip(np.digitize(dxn,XB)-1,0,nx_-1)
        np.add.at(cnt,(it,ix),1); np.add.at(one,(it,ix),(dh==1).astype(float))
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    print('fine-bin P(dh=1) table (rows dt/ell, cols dsp/ell):')
    print(np.round(frac,3)); print('counts:'); print(cnt.astype(int))
    tc=(TB[:-1]+TB[1:])/2; xc=(XB[:-1]+XB[1:])/2
    interp=RegularGridInterpolator((tc,xc),frac,bounds_error=False,fill_value=0.0)

    rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; tot=0.0; cntp=0
    for _ in range(10):
        n=NS//10
        dt=rng.random(n)*Tmax
        u=rng.random(n); rad=dt*u**(1/3)
        z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
        dxvec=z*rad[:,None]
        vol=(4*np.pi/3)*dt**3
        P=interp(np.column_stack([dt,rad]))
        tot+=np.sum(Tmax*vol*np.abs(dxvec[:,0])*P); cntp+=n
    print(f'Palm fine-bin estimate C1 = {tot/cntp:.3f} (measured direct flat ~1.42)')

# ===== phase54_plane.py =====
if False:  # archived verbatim: phase54_plane.py
    import numpy as np

    for seed in [8600,8601]:
        r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
        t=r.random(N)*Tt; X=r.random((N,3))*C
        order=np.argsort(t); t=t[order]; X=X[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
            dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        rho=N/(Tt*C**3); ell=rho**-0.25; nl=int(H.max())+1; kmid=nl//2
        edges=[]
        for lev in [kmid-1,kmid]:
            A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
            dx=np.abs(X[B][None,:,:]-X[A][:,None,:]); dx=np.minimum(dx,C-dx)
            dsp=np.sqrt(np.sum(dx*dx,axis=2)); dt=t[B][None,:]-t[A][:,None]
            m=(dsp<=4*ell)&(dt>=dsp); ii,jj=np.where(m)
            for a,b in zip(A[ii],B[jj]): edges.append((int(a),int(b)))
        side=X[:,0]>=5.0
        crossing=sum(1 for a,b in edges if side[a]!=side[b])
        total_area_ell2=2*(C*C)/ell**2  # two planes x=5 and seam x=0/10
        coeff_per_interface=(crossing/2)/total_area_ell2
        print(f'seed={seed} ell={ell:.3f} links={len(edges)} plane_crossing={crossing} coeff/interface={coeff_per_interface:.3f} (ball direct was ~1.42, Palm planar est ~2.3)')

# ===== phase55_palm_allpairs.py =====
if False:  # archived verbatim: phase55_palm_allpairs.py
    import numpy as np

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    slab=np.where((t>=5.0)&(t<7.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]
    TB=np.array([0,0.5,1.0,1.5,2.0,2.5,3.0,4.0]); XB=np.array([0,0.5,1.0,1.5,2.0,3.0,4.0001])
    nt_,nx_=len(TB)-1,len(XB)-1
    cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        dtn=dt/ell; dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
        it=np.clip(np.digitize(dtn,TB)-1,0,nt_-1); ix=np.clip(np.digitize(dxn,XB)-1,0,nx_-1)
        good=(dtn<4.0)&(dxn<=4.0)
        np.add.at(cnt,(it[good],ix[good]),1)
        sel=good&(dt>=dsp)&(dh==1)
        np.add.at(one,(it[sel],ix[sel]),1)
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    print('P(dh=1 and comparable | all pairs) by (dt/ell, dsp/ell):')
    print(np.round(frac,4))
    tc=(TB[:-1]+TB[1:])/2; xc=(XB[:-1]+XB[1:])/2
    from scipy.interpolate import RegularGridInterpolator
    interp=RegularGridInterpolator((tc,xc),frac,bounds_error=False,fill_value=0.0)

    rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; Rmax=4.0; tot=0.0; cntp=0
    volball=(4*np.pi/3)*Rmax**3
    for _ in range(10):
        n=NS//10
        dt=rng.random(n)*Tmax
        rad=Rmax*rng.random(n)**(1/3)
        z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
        dxvec=z*rad[:,None]
        P=interp(np.column_stack([dt,rad]))
        tot+=np.sum(Tmax*volball*np.abs(dxvec[:,0])*P); cntp+=n
    print(f'Palm all-pairs estimate C1 = {tot/cntp:.3f} (measured direct flat ~1.42, plane ~1.44)')

# ===== phase56_palm_finer.py =====
if False:  # archived verbatim: phase56_palm_finer.py
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    slab=np.where((t>=4.0)&(t<8.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]
    print(f'slab points={len(slab)} ell={ell:.3f}')

    def build_table(TB,XB):
        nt_,nx_=len(TB)-1,len(XB)-1
        cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
        for i in range(len(slab)):
            dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
            dtn=dt/ell; dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
            good=(dtn<4.0)&(dxn<=4.0)
            if not np.any(good): continue
            it=np.clip(np.digitize(dtn[good],TB)-1,0,nt_-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx_-1)
            np.add.at(cnt,(it,ix),1)
            sel=good.copy(); sel_idx=np.where(sel)[0]
            is1=(dt[sel_idx]>=dsp[sel_idx])&(dh[sel_idx]==1)
            np.add.at(one,(it[is1],ix[is1]),1)
        frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
        return frac

    def palm_estimate(frac,TB,XB):
        tc=(TB[:-1]+TB[1:])/2; xc=(XB[:-1]+XB[1:])/2
        interp=RegularGridInterpolator((tc,xc),frac,bounds_error=False,fill_value=0.0)
        rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; Rmax=4.0; tot=0.0; cntp=0
        volball=(4*np.pi/3)*Rmax**3
        for _ in range(10):
            n=NS//10
            dt=rng.random(n)*Tmax
            rad=Rmax*rng.random(n)**(1/3)
            z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
            P=interp(np.column_stack([dt,rad]))
            tot+=np.sum(Tmax*volball*np.abs(z[:,0]*rad)*P); cntp+=n
        return tot/cntp

    for name,TB,XB in [
        ('coarse (phase55 bins)',np.array([0,0.5,1.0,1.5,2.0,2.5,3.0,4.0]),np.array([0,0.5,1.0,1.5,2.0,3.0,4.0001])),
        ('fine (0.25ell dt bins)',np.arange(0,4.01,0.25),np.array([0,0.5,1.0,1.5,2.0,3.0,4.0001])),
    ]:
        frac=build_table(TB,XB)
        est=palm_estimate(frac,TB,XB)
        print(f'{name}: Palm raw={est:.3f} per-layer(x0.75)={est*0.75:.3f} (direct ~1.42)')

# ===== phase57_palm_interp.py =====
if False:  # archived verbatim: phase57_palm_interp.py
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    slab=np.where((t>=4.0)&(t<8.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]
    TB=np.arange(0,4.01,0.25); XB=np.array([0,0.5,1.0,1.5,2.0,3.0,4.0001])
    nt_,nx_=len(TB)-1,len(XB)-1
    cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        dtn=dt/ell; dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
        good=(dtn<4.0)&(dxn<=4.0)
        if not np.any(good): continue
        it=np.clip(np.digitize(dtn[good],TB)-1,0,nt_-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx_-1)
        np.add.at(cnt,(it,ix),1)
        sel=(dt>=dsp)&(dh==1)
        # map sel back: recompute indices for sel subset
        its=np.clip(np.digitize(dtn[sel],TB)-1,0,nt_-1); ixs=np.clip(np.digitize(dxn[sel],XB)-1,0,nx_-1)
        np.add.at(one,(its,ixs),1)
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    tc=(TB[:-1]+TB[1:])/2; xc=(XB[:-1]+XB[1:])/2

    def palm(Pfun):
        rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; Rmax=4.0; tot=0.0; cntp=0
        volball=(4*np.pi/3)*Rmax**3
        for _ in range(10):
            n=NS//10
            dt=rng.random(n)*Tmax; rad=Rmax*rng.random(n)**(1/3)
            z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
            P=Pfun(dt,rad)
            tot+=np.sum(Tmax*volball*np.abs(z[:,0]*rad)*P); cntp+=n
        return tot/cntp

    def P_step(dt,rad):
        it=np.clip(np.digitize(dt,TB)-1,0,nt_-1); ix=np.clip(np.digitize(rad,XB)-1,0,nx_-1)
        return frac[it,ix]

    interp_lin=RegularGridInterpolator((tc,xc),frac,bounds_error=False,fill_value=0.0)
    def P_lin(dt,rad): return interp_lin(np.column_stack([dt,rad]))

    eps=1e-4
    interp_log=RegularGridInterpolator((tc,xc),np.log(frac+eps),bounds_error=False,fill_value=np.log(eps))
    def P_log(dt,rad): return np.exp(interp_log(np.column_stack([dt,rad])))-eps

    for name,fun in [('step',P_step),('linear',P_lin),('log-linear',P_log)]:
        est=palm(fun)
        print(f'{name}: raw={est:.3f} per-layer(x0.75)={est*0.75:.3f} (direct ~1.42)')

# ===== phase58_palm_diamond2.py =====
if False:  # archived verbatim: phase58_palm_diamond2.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    # --- empirical all-pairs joint table from diamond slab ---
    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
    VB=[0,0.75,1.25,1.75,2.5,np.inf]; XB=[0,1,2,3,4.0001]; TB=[0,0.75,1.25,2.0,np.inf]
    nv,nx,nt=len(VB)-1,len(XB)-1,len(TB)-1
    cnt=np.zeros((nv,nx,nt)); one=np.zeros((nv,nx,nt))
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        dv=((taus[i+1:]-taus[i])/ell); dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
        good=dxn<=4.0
        if not np.any(good): continue
        dtau=np.sqrt(np.maximum(dt[good]**2-dsp[good]**2,0.0))/ell
        iv=np.clip(np.digitize(dv[good],VB)-1,0,nv-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        np.add.at(cnt,(iv,ix,it),1)
        sel=(dt[good]>=dsp[good])&(dh[good]==1)
        np.add.at(one,(iv[sel],ix[sel],it[sel]),1)
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    cnt_v=cnt.sum(axis=(1,2)); one_v=one.sum(axis=(1,2)); frac_v=one_v/np.maximum(cnt_v,1)
    print('marginal P(dh=1 and comp | dtau_vertex bin):',np.round(frac_v,4))

    def Pjoint(dv,dx_,dtau):
        iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        c=cnt[iv,ix,it]; f=frac[iv,ix,it]
        return np.where(c>=20,f,frac_v[iv])

    # --- Palm shell MC ---
    Tt=18.4
    def sample_shell(tau_lo,tau_hi,n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt-tt); keep=rad2<=lim*lim
            PP=np.column_stack([tt[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(4242)
    Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
    V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2; total=0.0; cntp=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0))
        comp=(dt*dt)>=dsp*dsp; dv=tauQ[None,:]-tP[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(dsp<=4.0,Pjoint(dv,dsp,dtau)*cross,0.0)
        total+=w.sum(); cntp+=w.size
    mean_w=total/cntp; C1=(V1*V2/area)*mean_w
    print(f'Palm diamond joint all-pairs: mean_w={mean_w:.6f} C1 per interface={C1:.3f} (measured direct ~1.93)')

# ===== phase59_intermediates.py =====
if False:  # archived verbatim: phase59_intermediates.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; M=len(slab)
    print(f'slab={M} ell={ell:.3f}')
    records=[]
    for i in range(M):
        dx=Xs[i+1:]-Xs[i]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        m=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(m): continue
        js=np.where(m)[0]+i+1
        for j in js:
            if j==i+1:
                mm=0
            else:
                # intermediates r in (i,j): p<r<q
                d1=np.sqrt(np.sum((Xs[i+1:j]-Xs[i])**2,axis=1)); d2=np.sqrt(np.sum((Xs[i+1:j]-Xs[j])**2,axis=1))
                mm=int(np.sum((ts[i+1:j]-ts[i]>=d1)&(ts[j]-ts[i+1:j]>=d2)))
            dtau=np.sqrt(max((ts[j]-ts[i])**2-dsp[j-i-1]**2,0.0))/ell
            records.append((mm,int(Hs[j]-Hs[i]),dtau))
    rec=np.array(records)
    print(f'comparable local pairs={len(rec)}')
    for lo,hi in [(0,0),(1,1),(2,2),(3,5),(6,10),(11,10**9)]:
        sel=(rec[:,0]>=lo)&(rec[:,0]<=hi)
        if np.sum(sel)>0:
            print(f' m in [{lo},{hi}]: n={int(np.sum(sel))} frac_dh1={np.mean(rec[sel,1]==1):.3f} mean_dh={np.mean(rec[sel,1]):.3f}')
    sel=rec[:,0]==0
    print(f'm=0 subset: frac dh=1 overall={np.mean(rec[sel,1]==1):.3f}')
    for lo,hi in [(0,0.5),(0.5,1.0),(1.0,2.0)]:
        s2=sel&(rec[:,2]>=lo)&(rec[:,2]<hi)
        print(f' m=0, dtau/ell[{lo},{hi}): n={int(np.sum(s2))} frac_dh1={np.mean(rec[s2,1]==1) if np.any(s2) else float("nan"):.3f}')

# ===== phase5_all.py =====
if False:  # archived verbatim: phase5_all.py
    import numpy as np

    print('=== A. Block-envelope BW test (XX chain) ===')
    def xx_K(N,L):
        start=(N-L)//2
        H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
        ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
        A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.T
        return K

    N=1000; L=120; K=xx_K(N,L)
    b=10; nb=L//b; xs=np.arange(L)-(L-1)/2; R=L/2
    # right-mover block basis
    VR=np.zeros((L,nb),dtype=complex)
    for B in range(nb):
        js=np.arange(B*b,(B+1)*b); VR[js,B]=np.exp(1j*(np.pi/2)*js)/np.sqrt(b)
    KR=VR.conj().T@K@VR; KR=(KR+KR.conj().T)/2
    leak=np.linalg.norm(K@VR-VR@KR)/np.linalg.norm(K@VR)
    print(f' L={L} block={b} nblocks={nb} leakage={leak:.3f}')
    evals,Vfull=np.linalg.eigh(K); evalsR,VR_eig=np.linalg.eigh(KR)
    centers=np.array([np.mean(xs[B*b:(B+1)*b]) for B in range(nb)])
    for B0 in [5,6]:
        x0=centers[B0]; psi0=VR[:,B0]; coeff=Vfull.T@psi0; coeffR=VR_eig.conj().T@(np.eye(nb)[B0])
        print(f' initial block {B0} x0={x0:.1f};  tau: full_mean  proj_mean  continuum_pred')
        for tau in [0,0.03,0.06,0.09,0.12,0.16]:
            psi=Vfull@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p/=p.sum(); mean_full=float(np.sum(p*xs))
            psiR=VR_eig@(np.exp(1j*tau*evalsR)*coeffR); pR=np.abs(psiR)**2; pR/=pR.sum(); mean_proj=float(np.sum(pR*centers))
            pred=R*np.tanh(np.arctanh(x0/R)-np.pi*tau)  # sign = exp(+i tau K) convention observed
            print(f'  {tau:.2f}: {mean_full:9.3f} {mean_proj:9.3f} {pred:9.3f}')

    print('\n=== B. 4D longest-chain wide-N scaling ===')
    def gen4_shape(T,Nt,seed):
        r=np.random.default_rng(seed); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])].astype(np.float32)

    def chain_rel_4d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=np.int32); rel=0
        for i in range(N):
            if i==0: Larr[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            c=np.count_nonzero(m); rel+=int(c); Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
        return int(Larr.max()), rel/(N*(N-1)/2)

    targets=[(2000,4),(5000,4),(12000,3),(20000,3),(30000,2)]
    pts=[]
    for Nt,nseed in targets:
        Ls=[]; fr=[]
        for sd in range(nseed):
            P=gen4_shape(6.0,Nt,9100+sd*17+Nt//1000); Lc,f=chain_rel_4d(P); Ls.append(Lc); fr.append(f)
        Lm=float(np.mean(Ls)); pts.append((Nt,Lm))
        print(f' N={Nt} seeds={nseed} <L>={Lm:.2f} +- {np.std(Ls,ddof=1) if nseed>1 else 0:.2f} values={Ls} L/N^1/4={Lm/Nt**0.25:.3f} frac={np.mean(fr):.4f}')
    Ns=np.array([p[0] for p in pts],float); Lms=np.array([p[1] for p in pts],float)
    slope=np.polyfit(np.log(Ns),np.log(Lms),1)[0]
    alpha=np.polyfit(np.log(np.log(Ns)),np.log(Lms)-0.25*np.log(Ns),1)[0]
    print(f' pure-power slope={slope:.3f} -> d={1/slope:.3f}')
    print(f' fixed-1/4 log-correction alpha={alpha:.3f}')
    for Nt,Lm in pts:
        print(f'  N={Nt} L/N^1/4={Lm/Nt**0.25:.3f}  L/[N^1/4 (lnN)^alpha_fit]={Lm/(Nt**0.25*(np.log(Nt))**alpha):.3f}')

# ===== phase60_clustering.py =====
if False:  # archived verbatim: phase60_clustering.py
    import numpy as np
    from pathlib import Path
    from scipy.spatial import cKDTree
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    coords=P/ell  # ell units, periodic not needed (diamond)
    tree=cKDTree(coords)
    nl=int(H.max())+1; kmid=nl//2
    for name,sel in [
        ('layer kmid',H==kmid),
        ('layer kmid-1',H==kmid-1),
        ('tau shell 8.5-9.5', (tau/ell>=8.5)&(tau/ell<9.5)),
        ('all points tau 7-11', (tau/ell>=7.0)&(tau/ell<11.0)),
    ]:
        idxs=np.where(sel)[0]
        neigh=tree.query_ball_point(coords[idxs],r=2.0)
        cnt=np.array([len(x)-1 for x in neigh])
        print(f'{name}: n={len(idxs)} mean neighbors within 2ell = {cnt.mean():.3f} median={np.median(cnt):.1f}')
    print('Poisson expectation within r=2ell (4D ball vol=2.618):',2.618)

# ===== phase61_hausdorff.py =====
if False:  # archived verbatim: phase61_hausdorff.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    def slab_graph(seed):
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2>=dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        kmid=int(H.max())//2
        subset=np.where(np.abs(H-kmid)<=2)[0]
        coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
        dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
        dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dx*0+dy*0) if False else np.minimum(dy,C-dy)
        Dsp=np.sqrt(dx*dx+dy*dy)
        rows=[]; cols=[]; data=[]
        for lev in range(kmid-2,kmid+3):
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
            for ii,a in enumerate(idxs):
                for b in idxs[np.argsort(sub[ii])[:6]]:
                    rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
        for lev in range(kmid-2,kmid+2):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
            for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
            for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
        return dijkstra(G,directed=False)

    for seed in [555,556]:
        Dg=slab_graph(seed)
        print(f'seed={seed} slab={Dg.shape[0]}')
        for p in [0.5,0.25,0.125]:
            epss=[]
            for s in range(5):
                r=np.random.default_rng(9000+s); keep=r.random(Dg.shape[0])<p
                if not np.any(keep): continue
                dmin=np.min(Dg[:,keep],axis=1); epss.append(np.max(dmin))
            print(f' p={p}: Hausdorff eps mean={np.mean(epss):.3f} max={np.max(epss):.3f} -> 4*eps={4*np.mean(epss):.3f} (compare H1 bars ~0.63/0.55/0.46 at these p from Phase 15)')

# ===== phase62_gaps.py =====
if False:  # archived verbatim: phase62_gaps.py
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    print('=== Gap1 check2: pi-flux half-plane bond slope vs Ly ===')
    def bond_profile(Lx,Ly):
        N=Lx*Ly
        def site(x,y): return y*Lx+x
        H=np.zeros((N,N),dtype=complex)
        for y in range(Ly):
            for x in range(Lx):
                i=site(x,y)
                if x+1<Lx:
                    j=site(x+1,y); H[i,j]=H[j,i]=-1.0
                if y+1<Ly:
                    j=site(x,y+1); sgn=(1.0 if x%2==0 else -1.0); H[i,j]=H[j,i]=-sgn
        evals,evecs=np.linalg.eigh(H); occ=evecs[:,:N//2]; C=occ@occ.conj().T
        A=np.array([site(x,y) for x in range(Lx//2) for y in range(Ly)])
        CA=C[np.ix_(A,A)]; nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-12,1-1e-12)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.conj().T; K=np.real_if_close(K).real
        pos={int(s):i for i,s in enumerate(A)}
        prof=[]
        for x in range(Lx//2-1):
            vals=[abs(K[pos[site(x,y)],pos[site(x+1,y)]]) for y in range(Ly)]
            d=(Lx//2-1)-x; prof.append((d,float(np.mean(vals))))
        prof.sort()
        return prof

    for Ly in [16,24,32]:
        prof=bond_profile(24,Ly)
        near=[(d,v) for d,v in prof if d<=4]
        slope=np.polyfit([d for d,v in near],[v for d,v in near],1)[0]
        print(f' Ly={Ly}: near-cut slope={slope:.3f} profile d=1..4: {[round(v,2) for d,v in near]}')

    print('\n=== Gap2 check2: Hausdorff quantiles under thinning (reuse slab graph) ===')
    # rebuild torus slab graph distances (seed555, as phase61)
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    def slab_Dg(seed):
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2>=dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
        coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
        dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
        dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
        Dsp=np.sqrt(dx*dx+dy*dy); rows=[]; cols=[]; data=[]
        for lev in range(kmid-2,kmid+3):
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
            for ii,a in enumerate(idxs):
                for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
        for lev in range(kmid-2,kmid+2):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
            for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
            for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
        return dijkstra(G,directed=False)

    Dg=slab_Dg(555)
    for p in [0.5,0.25,0.125]:
        qs=[]
        for s in range(5):
            r=np.random.default_rng(9000+s); keep=r.random(Dg.shape[0])<p
            dmin=np.min(Dg[:,keep],axis=1); qs.append([np.median(dmin),np.percentile(dmin,95),np.max(dmin)])
        qs=np.array(qs)
        print(f' p={p}: median_eps={qs[:,0].mean():.3f} p95_eps={qs[:,1].mean():.3f} max_eps={qs[:,2].mean():.3f} -> 4*median={4*qs[:,0].mean():.3f} (H1 bars ~0.63/0.55/0.46)')

    print('\n=== Gap3 check2: Palm conditioned on absolute t_mid ===')
    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    TB=np.array([0,0.75,1.5,2.25,3.0,4.0]); XB=np.array([0,1,2,3,4.0001])
    nt_,nx_=len(TB)-1,len(XB)-1
    tables={}
    for tlo,thi in [(4,6),(6,8)]:
        slab=np.where((t>=tlo)&(t<thi))[0]
        ts=t[slab]; Xs=X[slab]; Hs=H[slab]
        cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
        for i in range(len(slab)):
            dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
            dtn=dt/ell; dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
            good=(dtn<4.0)&(dxn<=4.0)
            if not np.any(good): continue
            it=np.clip(np.digitize(dtn[good],TB)-1,0,nt_-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx_-1)
            np.add.at(cnt,(it,ix),1)
            sel=(dt[good]>=dsp[good])&(dh[good]==1)
            np.add.at(one,(it[sel],ix[sel]),1)
        frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0); tables[(tlo,thi)]=frac
        tc=(TB[:-1]+TB[1:])/2; xc=(XB[:-1]+XB[1:])/2
        interp=RegularGridInterpolator((tc,xc),frac,bounds_error=False,fill_value=0.0)
        rng=np.random.default_rng(123); NS=1000000; Tmax=6.0; Rmax=4.0; tot=0.0; cntp=0
        volball=(4*np.pi/3)*Rmax**3
        for _ in range(10):
            nn=NS//10; dt=rng.random(nn)*Tmax; rad=Rmax*rng.random(nn)**(1/3)
            z=rng.normal(size=(nn,3)); z/=np.linalg.norm(z,axis=1)[:,None]
            P=interp(np.column_stack([dt,rad]))
            tot+=np.sum(Tmax*volball*np.abs(z[:,0]*rad)*P); cntp+=nn
        est=tot/cntp
        print(f' t_mid in [{tlo},{thi}): Palm raw={est:.3f} per-layer(x0.75)={est*0.75:.3f} (direct plane ~1.44)')

# ===== phase63_xxz_velocity.py =====
if False:  # archived verbatim: phase63_xxz_velocity.py
    import numpy as np
    from pathlib import Path
    from scipy.sparse.linalg import eigsh
    exec(open(Path(__file__).with_name('phase30_xxz.py')).read().split("\nN=18")[0])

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

# ===== phase64_bottleneck.py =====
if False:  # archived verbatim: phase64_bottleneck.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra, maximum_bipartite_matching
    from ripser import ripser

    def slab_Dg(seed):
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2>=dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
        coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
        dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
        dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
        Dsp=np.sqrt(dx*dx+dy*dy); rows=[]; cols=[]; data=[]
        for lev in range(kmid-2,kmid+3):
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
            for ii,a in enumerate(idxs):
                for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
        for lev in range(kmid-2,kmid+2):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
            for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
            for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
        return dijkstra(G,directed=False)

    def diagram(D):
        res=ripser(D,distance_matrix=True,maxdim=1,thresh=1.3)
        bars=res['dgms'][1]; fin=bars[np.isfinite(bars[:,1])]
        return fin[(fin[:,1]-fin[:,0])>0.03]

    def bottleneck(D1,D2):
        n1,n2=len(D1),len(D2); N=n1+n2
        if N==0: return 0.0
        def feasible(T):
            rows=[]; cols=[]
            # real-real block
            for i in range(n1):
                for j in range(n2):
                    if max(abs(D1[i,0]-D2[j,0]),abs(D1[i,1]-D2[j,1]))<=T:
                        rows.append(i); cols.append(j)
            # real -> diagonal (right side offset n2)
            for i in range(n1):
                if (D1[i,1]-D1[i,0])/2<=T: rows.append(i); cols.append(n2+i)
            # diagonal -> real
            for j in range(n2):
                if (D2[j,1]-D2[j,0])/2<=T: rows.append(n1+j); cols.append(j)
            # diagonal -> diagonal
            for i in range(n2):
                for j in range(n1):
                    rows.append(n1+i); cols.append(n2+j)
            g=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N))
            match=maximum_bipartite_matching(g,perm_type='row')
            return np.all(match>=0)
        lo,hi=0.0,1.0
        for _ in range(24):
            mid=(lo+hi)/2
            if feasible(mid): hi=mid
            else: lo=mid
        return hi

    Dg=slab_Dg(555); M=Dg.shape[0]
    Dfull=diagram(Dg)
    print(f'full: M={M} H1 bars(pers>0.03)={len(Dfull)} top={[round(float(x),3) for x in sorted(Dfull[:,1]-Dfull[:,0],reverse=True)[:4]]}')
    for p in [0.5,0.25,0.125]:
        r=np.random.default_rng(9100); keep=r.random(M)<p
        Dsub=diagram(Dg[np.ix_(keep,keep)])
        db=bottleneck(Dfull,Dsub)
        print(f'p={p}: kept={int(keep.sum())} bars={len(Dsub)} bottleneck={db:.3f}')

# ===== phase65_twist_noise.py =====
if False:  # archived verbatim: phase65_twist_noise.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    from scipy.sparse.csgraph import dijkstra, maximum_bipartite_matching
    from ripser import ripser

    print('=== Gap1 check: XXZ twist stiffness + susceptibility velocity (N=16 periodic) ===')
    def build_periodic(N,Delta,phi=0.0,hfield=0.0):
        dim=1<<N; s=np.arange(dim)
        diag=np.zeros(dim)
        rows=[]; cols=[]; data=[]
        for j in range(N):
            j1=(j+1)%N
            bj=(s>>(N-1-j))&1; bj1=(s>>(N-1-j1))&1
            diag += (Delta/4.0)*((2*bj-1)*(2*bj1-1))
            unlike=bj!=bj1
            src=s[unlike]; dst=src ^ ((1<<(N-1-j))|(1<<(N-1-j1)))
            if j<N-1:
                vals=np.full(len(src),0.5,dtype=complex)
            else:
                # boundary bond (N-1,0): phase e^{+i phi} if src has bit_{N-1}=0 (S+ there), else e^{-i phi}
                b_last=((src>>(N-1-(N-1)))&1)
                vals=0.5*np.where(b_last==0,np.exp(1j*phi),np.exp(-1j*phi))
            rows.append(src); cols.append(dst); data.append(vals)
        if hfield!=0.0:
            popcount=np.zeros(dim)
            for j in range(N): popcount += (s>>(N-1-j))&1
            diag += -hfield*(popcount-N/2)
        rows=np.concatenate(rows); cols=np.concatenate(cols); data=np.concatenate(data)
        H=sp.csr_matrix((data,(rows,cols)),shape=(dim,dim))+sp.diags(diag.astype(complex))
        return H

    def bethe_v(Delta):
        mu=np.arccos(np.clip(Delta,-1,1))
        return (np.pi/2)*(np.sin(mu)/mu) if mu>1e-9 else np.pi/2

    N=16
    for Delta in [0.0,0.5,1.0]:
        Ephis=[]
        for phi in [-0.4,-0.2,0.0,0.2,0.4]:
            H=build_periodic(N,Delta,phi=phi)
            val=eigsh(H,k=1,which='SA',tol=1e-10,maxiter=5000,return_eigenvectors=False)
            Ephis.append(float(val[0]))
        phis=np.array([-0.4,-0.2,0.0,0.2,0.4]); a2=np.polyfit(phis,Ephis,2)[0]
        rho_s=N*2*a2  # E''=2*a2 ; rho_s = N*E''
        # Sz=1 gap (first excited overall) -> v = sqrt(2*N*gap*rho_s)
        H0=build_periodic(N,Delta,phi=0.0)
        vals2=eigsh(H0,k=2,which='SA',tol=1e-10,maxiter=5000,return_eigenvectors=False)
        gap_sz1=float(abs(vals2[1]-vals2[0]))
        v=float(np.sqrt(2*N*gap_sz1*rho_s))
        print(f'Delta={Delta}: rho_s={rho_s:.3f} gap_Sz1={gap_sz1:.4f} v={v:.3f} Bethe v={bethe_v(Delta):.3f}')

    print('\n=== Gap2 check: jitter perturbation bottleneck ===')
    def slab_Dg(seed,jitter=0.0):
        r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
        t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
        order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
        H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
            m=(t[i]-t[:i])**2>=dx*dx+dy*dy
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
        coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
        if jitter>0:
            coords=np.mod(coords+r.normal(0,jitter,coords.shape),C)
        dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
        dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
        Dsp=np.sqrt(dx*dx+dy*dy); rows=[]; cols=[]; data=[]
        for lev in range(kmid-2,kmid+3):
            idxs=np.where(layers==lev)[0]
            if len(idxs)<2: continue
            sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
            for ii,a in enumerate(idxs):
                for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
        for lev in range(kmid-2,kmid+2):
            A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
            for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
            for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
        return dijkstra(G,directed=False)

    def diagram(D):
        res=ripser(D,distance_matrix=True,maxdim=1,thresh=1.3)
        bars=res['dgms'][1]; fin=bars[np.isfinite(bars[:,1])]
        return fin[(fin[:,1]-fin[:,0])>0.03]

    def bottleneck(D1,D2):
        n1,n2=len(D1),len(D2); NN=n1+n2
        def feasible(T):
            rows=[]; cols=[]
            for i in range(n1):
                for j in range(n2):
                    if max(abs(D1[i,0]-D2[j,0]),abs(D1[i,1]-D2[j,1]))<=T: rows.append(i); cols.append(j)
            for i in range(n1):
                if (D1[i,1]-D1[i,0])/2<=T: rows.append(i); cols.append(n2+i)
            for j in range(n2):
                if (D2[j,1]-D2[j,0])/2<=T: rows.append(n1+j); cols.append(j)
            for i in range(n2):
                for j in range(n1): rows.append(n1+i); cols.append(n2+j)
            g=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(NN,NN))
            match=maximum_bipartite_matching(g,perm_type='row')
            return np.all(match>=0)
        lo,hi=0.0,1.0
        for _ in range(24):
            mid=(lo+hi)/2
            if feasible(mid): hi=mid
            else: lo=mid
        return hi

    Dfull=slab_Dg(555,jitter=0.0); D1=diagram(Dfull)
    ell=(60.0)**-0.5
    for jit_ell in [0.3,0.6,1.0]:
        Dj=slab_Dg(555,jitter=jit_ell*ell); D2=diagram(Dj)
        print(f' jitter={jit_ell}ell: bottleneck={bottleneck(D1,D2):.3f} (stability bound ~2*jitter_graphdist; top bars 0.66/0.655)')

# ===== phase66_twist20_bottleneck2.py =====
if False:  # archived verbatim: phase66_twist20_bottleneck2.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    from scipy.sparse.csgraph import maximum_bipartite_matching
    from ripser import ripser
    from pathlib import Path
    exec(open(Path(r'D:\Projects\PHYSICS\Entanglement\phase65_twist_noise.py')).read().split("\nN=16\n")[0])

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
    exec(open(Path(r'D:\Projects\PHYSICS\Entanglement\phase64_bottleneck.py')).read().split("Dg=slab_Dg(555)")[0])
    Dg=slab_Dg(555); Dfull=diagram(Dg); M=Dg.shape[0]
    for p in [0.5,0.25]:
        r=np.random.default_rng(9100+int(p*1000)); keep=r.random(M)<p
        Dsub=diagram(Dg[np.ix_(keep,keep)])
        print(f'p={p}: kept={int(keep.sum())} bottleneck={bottleneck(Dfull,Dsub):.3f} (nested-mask values were 0.181/0.242)')

# ===== phase67_gaps13.py =====
if False:  # archived verbatim: phase67_gaps13.py
    import numpy as np
    from pathlib import Path
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    print('=== Gap1: pi-flux half-plane modular slope vs temperature ===')
    def bond_slope(Lx,Ly,beta):
        N=Lx*Ly
        def site(x,y): return y*Lx+x
        H=np.zeros((N,N),dtype=complex)
        for y in range(Ly):
            for x in range(Lx):
                i=site(x,y)
                if x+1<Lx:
                    j=site(x+1,y); H[i,j]=H[j,i]=-1.0
                if y+1<Ly:
                    j=site(x,y+1); sgn=(1.0 if x%2==0 else -1.0); H[i,j]=H[j,i]=-sgn
        evals,evecs=np.linalg.eigh(H)
        if np.isinf(beta): f=(evals<0).astype(float)
        else: f=1.0/(np.exp(np.clip(beta*evals,-60,60))+1.0)
        C=(evecs*f)@evecs.conj().T
        A=np.array([site(x,y) for x in range(Lx//2) for y in range(Ly)])
        CA=C[np.ix_(A,A)]; nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-12,1-1e-12)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.conj().T; K=np.real_if_close(K).real
        pos={int(s):i for i,s in enumerate(A)}; prof=[]
        for x in range(Lx//2-1):
            vals=[abs(K[pos[site(x,y)],pos[site(x+1,y)]]) for y in range(Ly)]
            prof.append((int((Lx//2-1)-x),float(np.mean(vals))))
        prof.sort(); near=[(d,v) for d,v in prof if d<=4]
        slope=np.polyfit([d for d,v in near],[v for d,v in near],1)[0]
        return slope,prof

    for beta in [np.inf,20.0,10.0,5.0,2.0,1.0]:
        s,prof=bond_slope(24,16,beta)
        print(f' beta={beta}: near-cut slope={s:.3f} profile d1..4={[round(v,2) for d,v in prof[:4]]}')

    print('\n=== Gap3: full-slab Palm integral (diamond, all-pairs joint table) ===')
    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9500); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
    VB=[0,0.75,1.25,1.75,2.5,np.inf]; XB=[0,1,2,3,4.0001]; TB=[0,0.75,1.25,2.0,np.inf]
    nv,nx,nt=len(VB)-1,len(XB)-1,len(TB)-1
    cnt=np.zeros((nv,nx,nt)); one=np.zeros((nv,nx,nt))
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        dv=((taus[i+1:]-taus[i])/ell); dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
        good=dxn<=4.0
        if not np.any(good): continue
        dtau=np.sqrt(np.maximum(dt[good]**2-dsp[good]**2,0.0))/ell
        iv=np.clip(np.digitize(dv[good],VB)-1,0,nv-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        np.add.at(cnt,(iv,ix,it),1)
        sel=(dt[good]>=dsp[good])&(dh[good]==1)
        np.add.at(one,(iv[sel],ix[sel],it[sel]),1)
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    cnt_v=cnt.sum(axis=(1,2)); one_v=one.sum(axis=(1,2)); frac_v=one_v/np.maximum(cnt_v,1)
    def Pjoint(dv,dx_,dtau):
        iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        c=cnt[iv,ix,it]; f=frac[iv,ix,it]
        return np.where(c>=20,f,frac_v[iv])

    Tt_e=18.4
    def sample_slab(n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt=rng.random(m)*Tt_e; xyz=(rng.random((m,3))-0.5)*Tt_e
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt_e-tt); keep=rad2<=lim*lim
            PP=np.column_stack([tt[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=7.0)&(tau<11.0)])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(4242)
    Ppts=sample_slab(2000,rng); Qpts=sample_slab(2000,rng)
    from scipy.integrate import quad
    def _topcap(tau0):
        rmax=(Tt_e**2-tau0**2)/(2*Tt_e)
        val,_=quad(lambda r:4*np.pi*r*r*((Tt_e-r)-np.sqrt(tau0**2+r*r)),0,rmax)
        return val
    Vslab=_topcap(7.0)-_topcap(11.0)
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2; total=0.0; cntp=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0)); dv=tauQ[None,:]-tP[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(dsp<=4.0,Pjoint(dv,dsp,dtau)*cross,0.0)
        total+=w.sum(); cntp+=w.size
    mean_w=total/cntp; Ctot=(Vslab**2/area)*mean_w
    # interfaces in slab: dtau range 4 ell * kappa(1.265)
    n_int=1.265*4.0
    print(f'Vslab={Vslab:.1f} mean_w={mean_w:.7f} Palm total={Ctot:.1f} per_interface(/{n_int:.2f})={Ctot/n_int:.3f} (direct ~1.93)')

# ===== phase68_correction.py =====
if False:  # archived verbatim: phase68_correction.py
    import numpy as np
    from scipy.integrate import quad

    T=18.4
    def topcap(tau0):
        rmax=(T*T-tau0*tau0)/(2*T)
        val,_=quad(lambda r:4*np.pi*r*r*((T-r)-np.sqrt(tau0*tau0+r*r)),0,rmax)
        return val

    def shell_vol(t1,t2):
        return topcap(t1)-topcap(t2)

    V1c=shell_vol(8.5,9.5); V2c=shell_vol(9.5,10.5)
    V1w=np.pi*(9.5**4-8.5**4)/24; V2w=np.pi*(10.5**4-9.5**4)/24
    corr=(V1c*V2c)/(V1w*V2w)
    print(f'V1 correct={V1c:.1f} (wrong {V1w:.1f}); V2 correct={V2c:.1f} (wrong {V2w:.1f}); correction factor={corr:.3f}')
    area=4*np.pi*4.91**2
    for name,mean_w in [('phase37 Gaussian',0.000200),('phase42 joint cond',0.000258),('phase58 all-pairs',0.000238)]:
        C1=(V1c*V2c/area)*mean_w
        print(f'{name}: mean_w={mean_w} corrected C1 per interface={C1:.3f} (direct ~1.93)')

# ===== phase69_palm_holdout.py =====
if False:  # archived verbatim: phase69_palm_holdout.py
    import numpy as np
    from pathlib import Path
    from scipy.spatial import cKDTree
    from scipy.integrate import quad
    exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

    T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
    P,N=gen4(T,rho,9501); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
    slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
    VB=[0,0.75,1.25,1.75,2.5,np.inf]; XB=[0,1,2,3,4.0001]; TB=[0,0.75,1.25,2.0,np.inf]
    nv,nx,nt=len(VB)-1,len(XB)-1,len(TB)-1
    cnt=np.zeros((nv,nx,nt)); one=np.zeros((nv,nx,nt))
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        dv=((taus[i+1:]-taus[i])/ell); dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
        good=dxn<=4.0
        if not np.any(good): continue
        dtau=np.sqrt(np.maximum(dt[good]**2-dsp[good]**2,0.0))/ell
        iv=np.clip(np.digitize(dv[good],VB)-1,0,nv-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        np.add.at(cnt,(iv,ix,it),1)
        sel=(dt[good]>=dsp[good])&(dh[good]==1)
        np.add.at(one,(iv[sel],ix[sel],it[sel]),1)
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    cnt_v=cnt.sum(axis=(1,2)); one_v=one.sum(axis=(1,2)); frac_v=one_v/np.maximum(cnt_v,1)
    def Pjoint(dv,dx_,dtau):
        iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        c=cnt[iv,ix,it]; f=frac[iv,ix,it]
        return np.where(c>=20,f,frac_v[iv])

    # direct height-1 crossing coeff on seed9501 (interfaces kmid-1->kmid, kmid->kmid+1), r=2.4 physical
    nl=int(H.max())+1; kmid=nl//2; rad=np.linalg.norm(X,axis=1)
    tot_cross=0
    for lev in [kmid-1,kmid]:
        A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
        treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=4*ell)
        for ii,p in enumerate(A):
            for jj in pairs[ii]:
                q=B[jj]
                if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2) and (rad[p]<=2.4)!=(rad[q]<=2.4):
                    tot_cross+=1
    area_phys=4*np.pi*2.4**2
    print(f'direct seed9501: crossing height-1 pairs={tot_cross} coeff/interface={tot_cross/2/(area_phys/ell**2):.3f}')

    # Palm shells with correct volumes
    Tt_e=18.4
    def topcap(tau0):
        rmax=(Tt_e**2-tau0**2)/(2*Tt_e)
        val,_=quad(lambda r:4*np.pi*r*r*((Tt_e-r)-np.sqrt(tau0**2+r*r)),0,rmax)
        return val
    V1c=topcap(8.5)-topcap(9.5); V2c=topcap(9.5)-topcap(10.5)
    def sample_shell(tau_lo,tau_hi,n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt=rng.random(m)*Tt_e; xyz=(rng.random((m,3))-0.5)*Tt_e
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt_e-tt); keep=rad2<=lim*lim
            PP=np.column_stack([tt[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
        return np.vstack(pts)[:n]

    rng=np.random.default_rng(4242)
    Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2; total=0.0; cntp=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0)); dv=tauQ[None,:]-tP[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(dsp<=4.0,Pjoint(dv,dsp,dtau)*cross,0.0)
        total+=w.sum(); cntp+=w.size
    mean_w=total/cntp; C1=(V1c*V2c/area)*mean_w
    print(f'V1c={V1c:.1f} V2c={V2c:.1f} mean_w={mean_w:.7f} Palm C1/interface={C1:.3f}')

# ===== phase6_all.py =====
if False:  # archived verbatim: phase6_all.py
    import numpy as np, sys
    sys.setrecursionlimit(100000)

    def gf2_rank(cols):
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c^=basis[p]
                else: basis[p]=c; rank+=1; break
        return rank

    def homology_from_U(U):
        M=len(U); parent=list(range(M))
        def find(z):
            while parent[z]!=z:
                parent[z]=parent[parent[z]]; z=parent[z]
            return z
        edges=[]; eidx={}
        for i in range(M):
            for j in range(i+1,M):
                if U[i]&U[j]:
                    eidx[(i,j)]=len(edges); edges.append((i,j)); ri,rj=find(i),find(j)
                    if ri!=rj: parent[rj]=ri
        b0=len(set(find(i) for i in range(M))); E=len(edges)
        if E==M*(M-1)//2: return b0,0,E
        cols=[]
        for i in range(M):
            for j in range(i+1,M):
                if (i,j) not in eidx: continue
                for k in range(j+1,M):
                    if (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
                        cm=0
                        for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
                        cols.append(cm)
        return b0,E-M+b0-gf2_rank(cols),E

    print('=== A. Smooth Hermite-window BW basis (XX chain) ===')
    def xx_K(N,L):
        start=(N-L)//2
        H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
        ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
        A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        return V@np.diag(np.log((1-nuc)/nuc))@V.T

    N=1000; L=120; K=xx_K(N,L); xs=np.arange(L)-(L-1)/2; R=L/2; kF=np.pi/2
    centers=np.arange(-54,60,12)  # 10 block centres
    sigma=6.0
    def hermite(m,y):
        if m==0: return np.ones_like(y)
        if m==1: return y
        if m==2: return (y*y-1)/np.sqrt(2)
        if m==3: return (y**3-3*y)/np.sqrt(6)
        raise ValueError

    def leakage_of_basis(W):
        Q,_=np.linalg.qr(W)
        KQ=Q.conj().T@K@Q; KQ=(KQ+KQ.conj().T)/2
        KW=K@Q; leak=np.linalg.norm(KW-Q@KQ)/np.linalg.norm(KW)
        return Q,KQ,leak

    # top-hat comparison (right movers, block 12)
    nb=len(centers); b=12
    Vt=np.zeros((L,nb),dtype=complex)
    for B in range(nb):
        js=np.arange(B*b,(B+1)*b); Vt[js,B]=np.exp(1j*kF*js)/np.sqrt(b)
    _,_,leak_top=leakage_of_basis(Vt)
    print(f' top-hat block basis leakage={leak_top:.3f}')
    basis_by_M={}
    for M in [1,2,3,4]:
        cols=[]
        for c0 in centers:
            y=(xs-c0)/sigma; env=np.exp(-y*y/2)*np.exp(1j*kF*np.arange(L))
            for m in range(M): cols.append(hermite(m,y)*env)
        W=np.column_stack(cols); Q,KQ,leak=leakage_of_basis(W); basis_by_M[M]=(Q,KQ,W)
        print(f' Hermite windows modes/block={M}: leakage={leak:.3f}')
    # trajectory: initial centre-block Gaussian (mode0 at centre +6), full vs projected (M=3)
    evals,Vfull=np.linalg.eigh(K)
    for M in [3]:
        Q,KQ,W=basis_by_M[M]; evalsQ,VQ=np.linalg.eigh(KQ)
        B0=5; x0=centers[B0]
        psi0=W[:,B0*M+0]; psi0=psi0/np.linalg.norm(psi0)
        coeff_full=Vfull.T@psi0; coeffQ=Q.conj().T@psi0
        print(f' trajectory M={M} initial block centre x0={x0}')
        print('  tau   full_mean  proj_mean  continuum')
        for tau in [0,0.04,0.08,0.12,0.16]:
            psi=Vfull@(np.exp(1j*tau*evals)*coeff_full); p=np.abs(psi)**2; mf=float(np.sum(p*xs)/p.sum())
            psi_site=Q@(VQ@(np.exp(1j*tau*evalsQ)*(VQ.conj().T@coeffQ))); pp=np.abs(psi_site)**2; mp=float(np.sum(pp*xs)/pp.sum())
            pred=R*np.tanh(np.arctanh(x0/R)-np.pi*tau)
            print(f'  {tau:.2f}  {mf:9.3f}  {mp:9.3f}  {pred:9.3f}')

    print('\n=== B. Periodic slice homology, multi-seed ===')
    def periodic_test(seed):
        r=np.random.default_rng(seed); T=4.0; C=4.0; rho=80.0; N=r.poisson(rho*T*C)
        t=r.random(N)*T; x=r.random(N)*C
        dt=t[:,None]-t[None,:]; dx=np.abs(x[:,None]-x[None,:]); dxc=np.minimum(dx,C-dx); LE=(dt>=0)&(dt>=dxc)
        band=np.where(np.abs(t-T/2)<0.25)[0]; band=band[np.argsort(x[band])]
        pick=np.linspace(0,len(band)-1,56).round().astype(int); A=band[sorted(set(pick))]; M=len(A)
        past=[]
        for a in A:
            mask=0
            for j in np.where(LE[a])[0]: mask|=(1<<int(j))
            past.append(mask)
        D=np.zeros((M,M),dtype=int)
        for i in range(M):
            for j in range(M): D[i,j]=(past[i]^past[j]).bit_count()
        np.fill_diagonal(D,10**9); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
        out=[]
        for f in [1.6,2.6,3.4,5.0,8.0,14.0]:
            Rad=f*d1; U=[]
            for i in range(M):
                mask=0
                for j in range(M):
                    if D[i,j]<=Rad: mask|=(1<<j)
                U.append(mask)
            b0,b1,E=homology_from_U(U); out.append((f,b0,b1))
        return out

    for sd in [555,556,557]:
        out=periodic_test(sd); plat=[f for f,b0,b1 in out if (b0,b1)==(1,1)]
        print(f' seed={sd}: plateau_Rf={plat} detail={out}')

    print('\n=== C. Min-cut coefficient, 8 seeds ===')
    def gen2(L,rho,seed):
        r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy(),N

    def cover_edges(u,v):
        N=len(u); edges=[]
        for i in range(N):
            fut=v[i+1:]
            if len(fut)==0: continue
            mask=fut>v[i]; vals=np.where(mask,fut,np.inf); cum=np.minimum.accumulate(vals)
            prevmin=np.empty_like(cum); prevmin[0]=np.inf; prevmin[1:]=cum[:-1]
            js=np.where(mask & (fut<prevmin))[0]+i+1
            for j in js: edges.append((i,int(j)))
        return edges

    class Dinic:
        def __init__(self,n): self.n=n; self.g=[[] for _ in range(n)]
        def add_edge(self,fr,to,cap):
            fwd=[to,cap,None]; rev=[fr,0,fwd]; fwd[2]=rev; self.g[fr].append(fwd); self.g[to].append(rev)
        def bfs(self,s,t):
            self.level=[-1]*self.n; q=[s]; self.level[s]=0
            for v in q:
                for to,cap,rev in self.g[v]:
                    if cap>0 and self.level[to]<0: self.level[to]=self.level[v]+1; q.append(to)
            return self.level[t]>=0
        def dfs(self,v,t,f):
            if v==t: return f
            for i in range(self.it[v],len(self.g[v])):
                self.it[v]=i; e=self.g[v][i]; to,cap,rev=e
                if cap>0 and self.level[v]<self.level[to]:
                    ret=self.dfs(to,t,f if f<cap else cap)
                    if ret: e[1]-=ret; rev[1]+=ret; return ret
            return 0
        def maxflow(self,s,t):
            flow=0
            while self.bfs(s,t):
                self.it=[0]*self.n
                while True:
                    f=self.dfs(s,t,10**9)
                    if not f: break
                    flow+=f
            return flow

    def mincut_once(L,rho,seed):
        u,v,N=gen2(L,rho,seed); edges=cover_edges(u,v)
        indeg=np.zeros(N,int); outdeg=np.zeros(N,int)
        for a,b in edges: outdeg[a]+=1; indeg[b]+=1
        S=N; T=N+1; din=Dinic(N+2); INF=N+5
        for a,b in edges: din.add_edge(a,b,1)
        for a in np.where(indeg==0)[0]: din.add_edge(S,int(a),INF)
        for a in np.where(outdeg==0)[0]: din.add_edge(int(a),T,INF)
        return din.maxflow(S,T)

    rho=120.0; ell0=1/np.sqrt(rho); means=[]
    for L in [3.0,4.0,5.0]:
        vals=[]
        for si in range(8):
            seed=7000+int(L*10)*100+si; vals.append(mincut_once(L,rho,seed))
        vals=np.array(vals,float); means.append((L,vals.mean()))
        print(f' L={L}: cuts={vals.astype(int)} mean={vals.mean():.2f} +- {vals.std(ddof=1):.2f}; ratio_uv={vals.mean()/(L/ell0):.3f} ratio_spacetime={vals.mean()/(L/ell0)/np.sqrt(2):.3f}')
    Ls=np.array([m[0] for m in means]); cs=np.array([m[1] for m in means])
    slope=np.polyfit(np.log(Ls),np.log(cs),1)[0]
    print(f' fit logcut vs logL slope={slope:.3f}')

# ===== phase6_fix.py =====
if False:  # archived verbatim: phase6_fix.py
    import numpy as np

    def xx_K(N,L):
        start=(N-L)//2
        H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
        ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
        A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        return V@np.diag(np.log((1-nuc)/nuc))@V.T

    N=1000; L=120; K=xx_K(N,L); xs=np.arange(L)-(L-1)/2; R=L/2; kF=np.pi/2
    centers=np.arange(-54,60,12); sigma=6.0; M=3
    def hermite(m,y):
        return [np.ones_like(y), y, (y*y-1)/np.sqrt(2)][m]
    cols=[]
    for c0 in centers:
        y=(xs-c0)/sigma; env=np.exp(-y*y/2)*np.exp(1j*kF*np.arange(L))
        for m in range(M): cols.append(hermite(m,y)*env)
    W=np.column_stack(cols); Q,_=np.linalg.qr(W); KQ=Q.conj().T@K@Q; KQ=(KQ+KQ.conj().T)/2
    evals,Vfull=np.linalg.eigh(K); evalsQ,VQ=np.linalg.eigh(KQ)
    for B0 in [4,5]:
        x0=centers[B0]; psi0=W[:,B0*M+0]; psi0=psi0/np.linalg.norm(psi0)
        coeff_full=Vfull.T@psi0; coeffQ=Q.conj().T@psi0
        print(f'initial block B0={B0} x0={x0} (mode0 Gaussian)')
        print(' tau   full_mean  proj_mean  continuum')
        for tau in [0,0.04,0.08,0.12,0.16]:
            psi=Vfull@(np.exp(1j*tau*evals)*coeff_full); p=np.abs(psi)**2; mf=float(np.sum(p*xs)/p.sum())
            psi_site=Q@(VQ@(np.exp(1j*tau*evalsQ)*(VQ.conj().T@coeffQ))); pp=np.abs(psi_site)**2; mp=float(np.sum(pp*xs)/pp.sum())
            pred=R*np.tanh(np.arctanh(x0/R)-np.pi*tau)
            print(f' {tau:.2f}  {mf:9.3f}  {mp:9.3f}  {pred:9.3f}')

# ===== phase70_synthheight.py =====
if False:  # archived verbatim: phase70_synthheight.py
    import numpy as np
    from scipy.integrate import quad
    from scipy.interpolate import RegularGridInterpolator

    rng=np.random.default_rng(777)
    Tt=18.4; ell=1.0; kappa=1.265; intercept=-0.957; sigma_h=0.60; Lc=2.5
    # Gaussian random field xi on grid (ell units), correlation length Lc
    axes=[np.arange(0,18.51,0.5),np.arange(-9.2,9.21,0.5),np.arange(-9.2,9.21,0.5),np.arange(-9.2,9.21,0.5)]
    shape=[len(a) for a in axes]
    white=rng.normal(size=shape)
    F=np.fft.fftn(white)
    ks=[2*np.pi*np.fft.fftfreq(n,d=0.5) for n in shape]
    K2=(ks[0][:,None,None,None]**2+ks[1][None,:,None,None]**2+ks[2][None,None,:,None]**2+ks[3][None,None,None,:]**2)
    filt=np.exp(-(K2*Lc**2)/4.0)
    field=np.real(np.fft.ifftn(F*filt))
    # normalize std over diamond-interior grid points to sigma_h
    tt,xx,yy,zz=np.meshgrid(axes[0],axes[1],axes[2],axes[3],indexing='ij')
    rad=np.sqrt(xx**2+yy**2+zz**2); inside=(rad<=np.minimum(tt,Tt-tt))
    field=field*(sigma_h/field[inside].std())
    interp=RegularGridInterpolator(axes,field,bounds_error=False,fill_value=0.0)

    def sample_slab(n):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt2=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt2,Tt-tt2); keep=rad2<=lim*lim
            PP=np.column_stack([tt2[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=7.0)&(tau<11.0)])
        return np.vstack(pts)[:n]

    def synth_h(Pt):
        tau=np.sqrt(np.maximum(Pt[:,0]**2-np.sum(Pt[:,1:]**2,axis=1),0.0))
        xi=interp(Pt)
        return np.rint(kappa*tau+intercept+xi).astype(int),tau

    Ppts=sample_slab(2000); Qpts=sample_slab(2000)
    hP,tauP=synth_h(Ppts); hQ,tauQ=synth_h(Qpts)
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; total=0.0; cntp=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; h1=hP[i0:i0+250]; rP=radP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); comp=(dt*dt)>=dsp*dsp
        dh=hQ[None,:]-h1[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(comp&(dh==1),cross,0.0)
        total+=w.sum(); cntp+=w.size
    mean_w=total/cntp
    def topcap(tau0):
        rmax=(Tt**2-tau0**2)/(2*Tt)
        val,_=quad(lambda r:4*np.pi*r*r*((Tt-r)-np.sqrt(tau0**2+r*r)),0,rmax)
        return val
    Vslab=topcap(7.0)-topcap(11.0); area=4*np.pi*rball**2
    Ctot=(Vslab**2/area)*mean_w; per=Ctot/(kappa*4.0)
    print(f'Vslab={Vslab:.1f} mean_w={mean_w:.7f}')
    print(f'synthetic-height Palm: total coeff={Ctot:.3f} per-interface={per:.3f} (direct ~1.93-2.03)')

# ===== phase71_synth_scan.py =====
if False:  # archived verbatim: phase71_synth_scan.py
    import numpy as np
    from scipy.integrate import quad
    from scipy.interpolate import RegularGridInterpolator
    from scipy.stats import norm, skewnorm

    Tt=18.4; kappa=1.265; intercept=-0.957
    axes=[np.arange(0,18.51,0.5),np.arange(-9.2,9.21,0.5),np.arange(-9.2,9.21,0.5),np.arange(-9.2,9.21,0.5)]
    shape=[len(a) for a in axes]
    tt,xx,yy,zz=np.meshgrid(axes[0],axes[1],axes[2],axes[3],indexing='ij')
    rad=np.sqrt(xx**2+yy**2+zz**2); inside=(rad<=np.minimum(tt,Tt-tt))
    ks=[2*np.pi*np.fft.fftfreq(n,d=0.5) for n in shape]
    K2=(ks[0][:,None,None,None]**2+ks[1][None,:,None,None]**2+ks[2][None,None,:,None]**2+ks[3][None,None,None,:]**2)

    def make_field(rng,Lc,sigma_h,skew=False):
        white=rng.normal(size=shape)
        F=np.fft.fftn(white)
        field=np.real(np.fft.ifftn(F*np.exp(-(K2*Lc**2)/4.0)))
        field=field*(sigma_h/field[inside].std())
        if skew:
            u=norm.cdf(field/sigma_h)
            u=np.clip(u,1e-9,1-1e-9)
            tr=skewnorm.ppf(u,a=1.2)
            tr=tr-(tr[inside].mean()); tr=tr*(sigma_h/tr[inside].std())
            field=tr
        return RegularGridInterpolator(axes,field,bounds_error=False,fill_value=0.0)

    def sample_slab(n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt2=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt2,Tt-tt2); keep=rad2<=lim*lim
            PP=np.column_stack([tt2[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=7.0)&(tau<11.0)])
        return np.vstack(pts)[:n]

    rng_pos=np.random.default_rng(999)
    Ppts=sample_slab(2000,rng_pos); Qpts=sample_slab(2000,rng_pos)
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2
    def topcap(tau0):
        rmax=(Tt**2-tau0**2)/(2*Tt)
        val,_=quad(lambda r:4*np.pi*r*r*((Tt-r)-np.sqrt(tau0**2+r*r)),0,rmax)
        return val
    Vslab=topcap(7.0)-topcap(11.0)

    def palm_coeff(interp):
        hP=np.rint(kappa*tauP+intercept+interp(Ppts)).astype(int)
        hQ=np.rint(kappa*tauQ+intercept+interp(Qpts)).astype(int)
        total=0.0; cntp=0
        for i0 in range(0,len(Ppts),250):
            P=Ppts[i0:i0+250]; h1=hP[i0:i0+250]; rP=radP[i0:i0+250]
            dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
            dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau2=dt*dt-dsp*dsp
            comp=dtau2>=0; dh=hQ[None,:]-h1[:,None]
            cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
            w=np.where(comp&(dh==1),cross,0.0)
            total+=w.sum(); cntp+=w.size
        Ctot=(Vslab**2/area)*(total/cntp)
        return Ctot/(kappa*4.0)

    for (sigma_h,Lc,skew) in [(0.6,2.5,False),(0.6,2.5,True),(0.5,2.5,False),(0.7,2.5,False),(0.6,1.5,False),(0.6,4.0,False)]:
        rng=np.random.default_rng(777)
        interp=make_field(rng,Lc,sigma_h,skew)
        print(f'sigma={sigma_h} Lc={Lc} skew={skew}: C1/interface={palm_coeff(interp):.3f} (direct ~1.93-2.03)')

# ===== phase72_missing.py =====
if False:  # archived verbatim: phase72_missing.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import eigsh
    from scipy.stats import norm
    from ripser import ripser
    from pathlib import Path

    print('=== A. T^3 spatial slice persistence (4D spacetime) ===')
    r=np.random.default_rng(4321); Tt=3.5; C=2.5; rho=80.0; N=r.poisson(rho*Tt*C**3)
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
    coords=X[subset]; layers=H[subset]; M=len(subset)
    print(f'N={N} hmax={H.max()} slab={M}')
    dx=np.abs(coords[:,None,:]-coords[None,:,:]); dx=np.minimum(dx,C-dx)
    Dsp=np.sqrt(np.sum(dx*dx,axis=2))
    rows=[]; cols=[]; data=[]
    for lev in range(kmid-2,kmid+3):
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
        for ii,a in enumerate(idxs):
            for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
    for lev in range(kmid-2,kmid+2):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
        for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
    Dg=dijkstra(G,directed=False)
    if M>420:
        pick=np.sort(r.choice(M,size=420,replace=False)); Duse=Dg[np.ix_(pick,pick)]
    else:
        Duse=Dg
    print(f'using {Duse.shape[0]} pts, finite={np.mean(np.isfinite(Duse)):.3f}')
    res=ripser(Duse,distance_matrix=True,maxdim=3,thresh=1.6)
    for dim in [1,2,3]:
        bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
        print(f' dim{dim} top persistences={[round(float(pers[i]),3) for i in o[:5]]}')

    print('\n=== B. XXZ modular spreading at N=20 (Delta=0.5) ===')
    exec(open(Path(r'D:\Projects\PHYSICS\Entanglement\phase30_xxz.py')).read().split("\nN=18")[0])
    N20=20; Lsub=10; center=4; dim=1<<Lsub
    idx=np.arange(dim); bitc=(idx>>(Lsub-1-center))&1
    Szc=np.diag(np.where(bitc==1,0.5,-0.5)).astype(float)
    H20=build_H(N20,0.5)
    vals,vecs=eigsh(H20,k=1,which='SA',tol=1e-10,maxiter=5000)
    psi=vecs[:,0]
    Psi=psi.reshape(1<<Lsub,1<<(N20-Lsub)); rho=Psi@Psi.conj().T
    ev,V=np.linalg.eigh(rho); ev=np.clip(ev,1e-14,1)
    Km=V@np.diag(-np.log(ev))@V.conj().T; Km=np.real_if_close(Km).real
    keval,Vk=np.linalg.eigh(Km); Oe=Vk.T@Szc@Vk
    for tau in [0.0,0.25,0.5,1.0,2.0]:
        if tau==0: Ot=Szc.astype(complex)
        else:
            Mmat=Oe*np.exp(1j*tau*(keval[:,None]-keval[None,:])); Ot=Vk@Mmat@Vk.T
        ws=[round(float(interval_weight(Ot,Lsub,center,R)),3) for R in [0,1,2,3,4]]
        print(f' tau={tau}: weights R0..4={ws} (N=18,Delta=0.5 was R0: 1->0.67 at tau=0.25)')

    print('\n=== C. Correlated-Gaussian height Palm integral (flat) ===')
    rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; Rmax=6.0
    kappa=1.35; sigma_h=0.60; Lc=2.5
    tot=0.0; cntp=0; volball=(4*np.pi/3)*Rmax**3
    for _ in range(10):
        n=NS//10
        dt=rng.random(n)*Tmax
        rad=Rmax*rng.random(n)**(1/3)
        z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
        dxvec=z*rad[:,None]
        comp=rad<=dt
        sd=np.sqrt(2*sigma_h**2*(1-np.exp(-rad**2/(2*Lc**2))))
        sd=np.maximum(sd,1e-9)
        mu=kappa*dt
        P=norm.cdf((1.5-mu)/sd)-norm.cdf((0.5-mu)/sd)
        tot+=np.sum(Tmax*volball*np.abs(dxvec[:,0])*np.where(comp,P,0.0)); cntp+=n
    raw=tot/cntp
    print(f'Palm raw={raw:.3f} per-layer(x0.75)={raw*0.75:.3f} (direct flat ~1.42)')

# ===== phase73_palm_m0.py =====
if False:  # archived verbatim: phase73_palm_m0.py
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho=N/(Tt*C**3); ell=rho**-0.25
    slab=np.where((t>=5.0)&(t<7.0))[0]
    ts=t[slab]; Xs=X[slab]; Hs=H[slab]
    TB=np.array([0,0.5,1.0,1.5,2.0,2.5,3.0,4.0]); XB=np.array([0,1,2,3,4.0001])
    nt_,nx_=len(TB)-1,len(XB)-1
    cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
    npairs=0
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        comp=(dsp<=4*ell)&(dt>=dsp)
        if not np.any(comp): continue
        js=np.where(comp)[0]+i+1
        for jj,j in enumerate(js):
            if j==i+1:
                mm=0
            else:
                d1=np.sqrt(np.sum((Xs[i+1:j]-Xs[i])**2,axis=1)); d2=np.sqrt(np.sum((Xs[i+1:j]-Xs[j])**2,axis=1))
                mm=int(np.sum((ts[i+1:j]-ts[i]>=d1)&(ts[j]-ts[i+1:j]>=d2)))
            if mm>0: continue
            it=int(np.clip(np.digitize(dt[j-i-1]/ell,TB)-1,0,nt_-1)); ix=int(np.clip(np.digitize(dsp[j-i-1]/ell,XB)-1,0,nx_-1))
            cnt[it,ix]+=1; npairs+=1
            if Hs[j]-Hs[i]==1: one[it,ix]+=1
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    print(f'm=0 comparable pairs={npairs}')
    print('P(dh=1 | m=0, dt/ell x dsp/ell):'); print(np.round(frac,3)); print('counts:'); print(cnt.astype(int))
    tc=(TB[:-1]+TB[1:])/2; xc=(XB[:-1]+XB[1:])/2
    interp=RegularGridInterpolator((tc,xc),frac,bounds_error=False,fill_value=0.0)

    rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; Rmax=4.0; tot=0.0; cntp=0
    volball=(4*np.pi/3)*Rmax**3
    for _ in range(10):
        n=NS//10
        dt_=rng.random(n)*Tmax; rad=Rmax*rng.random(n)**(1/3)
        z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
        dxvec=z*rad[:,None]
        dtau=np.sqrt(np.maximum(dt_**2-rad**2,0.0))
        void=np.exp(-np.pi*dtau**4/24.0)
        P=interp(np.column_stack([dt_,rad]))
        w=np.where(rad<=dt_,void*P,0.0)
        tot+=np.sum(Tmax*volball*np.abs(dxvec[:,0])*w); cntp+=n
    raw=tot/cntp
    print(f'Palm(m=0 factorization): raw={raw:.3f} per-layer(x0.75)={raw*0.75:.3f} (direct flat ~1.42)')

# ===== phase74_campaigns.py =====
if False:  # archived verbatim: phase74_campaigns.py
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import eigsh
    from scipy.integrate import quad
    from ripser import ripser
    from pathlib import Path

    print('=== A. T^3 persistence, denser (rho=160) ===')
    r=np.random.default_rng(4321); Tt=3.5; C=2.5; rho=160.0; N=r.poisson(rho*Tt*C**3)
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
    coords=X[subset]; layers=H[subset]; M=len(subset)
    print(f'N={N} hmax={H.max()} slab={M}')
    dx=np.abs(coords[:,None,:]-coords[None,:,:]); dx=np.minimum(dx,C-dx)
    Dsp=np.sqrt(np.sum(dx*dx,axis=2)); rows=[]; cols=[]; data=[]
    for lev in range(kmid-2,kmid+3):
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
        for ii,a in enumerate(idxs):
            for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
    for lev in range(kmid-2,kmid+2):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
        for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
    Dg=dijkstra(G,directed=False)
    pick=np.sort(r.choice(M,size=min(500,M),replace=False)); Duse=Dg[np.ix_(pick,pick)]
    print(f'using {Duse.shape[0]} pts finite={np.mean(np.isfinite(Duse)):.3f}')
    res=ripser(Duse,distance_matrix=True,maxdim=3,thresh=1.3)
    for dim in [1,2,3]:
        bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
        print(f' dim{dim} top={[round(float(pers[i]),3) for i in o[:5]]}')

    print('\n=== B. XXZ modular spreading N=20 (Delta=0.5) ===')
    exec(open(Path(r'D:\Projects\PHYSICS\Entanglement\phase30_xxz.py')).read().split("\nN=18")[0])
    N20=20; Lsub=10; center=4; dim=1<<Lsub
    idx=np.arange(dim); bitc=(idx>>(Lsub-1-center))&1
    Szc=np.diag(np.where(bitc==1,0.5,-0.5)).astype(float)
    H20=build_H(N20,0.5)
    vals,vecs=eigsh(H20,k=1,which='SA',tol=1e-10,maxiter=5000)
    psi=vecs[:,0]; Psi=psi.reshape(1<<Lsub,1<<(N20-Lsub)); rhoA=Psi@Psi.conj().T
    ev,V=np.linalg.eigh(rhoA); ev=np.clip(ev,1e-14,1)
    Km=V@np.diag(-np.log(ev))@V.conj().T; Km=np.real_if_close(Km).real
    keval,Vk=np.linalg.eigh(Km); Oe=Vk.T@Szc@Vk
    for tau in [0.0,0.25,0.5,1.0,2.0]:
        if tau==0: Ot=Szc.astype(complex)
        else:
            Mmat=Oe*np.exp(1j*tau*(keval[:,None]-keval[None,:])); Ot=Vk@Mmat@Vk.T
        ws=[round(float(interval_weight(Ot,Lsub,center,R)),3) for R in [0,1,2,3,4]]
        print(f' tau={tau}: weights R0..4={ws}')

    print('\n=== C. Full-slab joint Palm (diamond, correct volumes) ===')
    exec(open(Path(r'D:\Projects\PHYSICS\Entanglement\phase19_links.py')).read().split("T=6.0; rho=70.0")[0])
    T=9.0; rho_d=15000/(np.pi*T**4/24); ell_d=rho_d**-0.25
    P,N=gen4(T,rho_d,9500); Hd=heights_nd(P)
    td=P[:,0]; Xd=P[:,1:]; taud=np.sqrt(np.maximum(td**2-np.sum(Xd*Xd,axis=1),0.0))
    slab=np.where((taud/ell_d>=7.0)&(taud/ell_d<11.0))[0]
    ts=td[slab]; Xs=Xd[slab]; Hs=Hd[slab]; taus=taud[slab]
    VB=[0,0.75,1.25,1.75,2.5,np.inf]; XB=[0,1,2,3,4.0001]; TB=[0,0.75,1.25,2.0,np.inf]
    nv,nx,nt=len(VB)-1,len(XB)-1,len(TB)-1
    cnt=np.zeros((nv,nx,nt)); one=np.zeros((nv,nx,nt))
    for i in range(len(slab)):
        dx=np.abs(Xs[i+1:]-Xs[i]); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
        dv=((taus[i+1:]-taus[i])/ell_d); dxn=dsp/ell_d; dh=(Hs[i+1:]-Hs[i])
        good=dxn<=4.0
        if not np.any(good): continue
        dtau=np.sqrt(np.maximum(dt[good]**2-dsp[good]**2,0.0))/ell_d
        iv=np.clip(np.digitize(dv[good],VB)-1,0,nv-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        np.add.at(cnt,(iv,ix,it),1)
        sel=(dt[good]>=dsp[good])&(dh[good]==1)
        np.add.at(one,(iv[sel],ix[sel],it[sel]),1)
    frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
    cnt_v=cnt.sum(axis=(1,2)); one_v=one.sum(axis=(1,2)); frac_v=one_v/np.maximum(cnt_v,1)
    def Pjoint(dv,dx_,dtau):
        iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
        c=cnt[iv,ix,it]; f=frac[iv,ix,it]
        return np.where(c>=20,f,frac_v[iv])

    Tt_e=18.4
    def topcap(tau0):
        rmax=(Tt_e**2-tau0**2)/(2*Tt_e)
        val,_=quad(lambda r_:4*np.pi*r_*r_*((Tt_e-r_)-np.sqrt(tau0**2+r_*r_)),0,rmax)
        return val
    Vslab=topcap(7.0)-topcap(11.0)
    def sample_slab(n,rng):
        pts=[]
        while sum(len(p) for p in pts)<n:
            m=8192; tt=rng.random(m)*Tt_e; xyz=(rng.random((m,3))-0.5)*Tt_e
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt_e-tt); keep=rad2<=lim*lim
            PP=np.column_stack([tt[keep],xyz[keep]])
            tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
            pts.append(PP[(tau>=7.0)&(tau<11.0)])
        return np.vstack(pts)[:n]

    rng2=np.random.default_rng(4242)
    Ppts=sample_slab(2000,rng2); Qpts=sample_slab(2000,rng2)
    tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
    tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
    radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
    rball=4.91; area=4*np.pi*rball**2; total=0.0; cntp=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0)); dv=tauQ[None,:]-tP[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(dsp<=4.0,Pjoint(dv,dsp,dtau)*cross,0.0)
        total+=w.sum(); cntp+=w.size
    mean_w=total/cntp; Ctot=(Vslab**2/area)*mean_w; kappa_d=1.265
    print(f'Vslab={Vslab:.1f} mean_w={mean_w:.7f} Palm total coeff={Ctot:.3f} per_interface(/{kappa_d*4:.2f})={Ctot/(kappa_d*4):.3f} (direct ~1.93)')

# ===== phase7_dh.py =====
if False:  # archived verbatim: phase7_dh.py
    import numpy as np, sys
    sys.setrecursionlimit(100000)
    from pathlib import Path as _P; exec(open(_P(__file__).with_name('phase7_slice_mincut.py')).read().split("rho=120.0")[0])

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

# ===== phase7_slice_mincut.py =====
if False:  # archived verbatim: phase7_slice_mincut.py
    import numpy as np, sys
    sys.setrecursionlimit(100000)

    class BITMax:
        def __init__(self,n): self.n=n; self.a=[0]*(n+1)
        def query(self,i):
            if i<0: return 0
            i+=1; r=0
            while i>0:
                if self.a[i]>r: r=self.a[i]
                i-=i&-i
            return r
        def update(self,i,val):
            i+=1
            while i<=self.n:
                if val>self.a[i]: self.a[i]=val
                i+=i&-i

    def gen2(L,rho,seed):
        r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy(),N

    def heights_longest(u,v):
        comp={val:i for i,val in enumerate(np.unique(v))}; bit=BITMax(len(comp)); h=np.empty(len(u),dtype=int); N=len(u); i=0
        while i<N:
            j=i
            while j<N and u[j]==u[i]: j+=1
            vals=[]
            for k in range(i,j):
                cur=bit.query(comp[v[k]])+1; h[k]=cur; vals.append((comp[v[k]],cur))
            for idx,val in vals: bit.update(idx,val)
            i=j
        return h,int(h.max())

    def stacked_edges(u,v,rho_seed=0):
        N=len(u); h,hmax=heights_longest(u,v); x=(u-v)/2
        dh=4; layer=h//dh; nl=int(layer.max())+1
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
        return sorted(edges),layer,nl,h

    class Dinic:
        def __init__(self,n): self.n=n; self.g=[[] for _ in range(n)]
        def add_edge(self,fr,to,cap):
            fwd=[to,cap,None]; rev=[fr,0,fwd]; fwd[2]=rev; self.g[fr].append(fwd); self.g[to].append(rev)
        def bfs(self,s,t):
            self.level=[-1]*self.n; q=[s]; self.level[s]=0
            for v in q:
                for to,cap,rev in self.g[v]:
                    if cap>0 and self.level[to]<0: self.level[to]=self.level[v]+1; q.append(to)
            return self.level[t]>=0
        def dfs(self,v,t,f):
            if v==t: return f
            for i in range(self.it[v],len(self.g[v])):
                self.it[v]=i; e=self.g[v][i]; to,cap,rev=e
                if cap>0 and self.level[v]<self.level[to]:
                    ret=self.dfs(to,t,f if f<cap else cap)
                    if ret: e[1]-=ret; rev[1]+=ret; return ret
            return 0
        def maxflow(self,s,t):
            flow=0
            while self.bfs(s,t):
                self.it=[0]*self.n
                while True:
                    f=self.dfs(s,t,10**9)
                    if not f: break
                    flow+=f
            return flow

    rho=120.0; ell_tx=1/np.sqrt(2*rho)
    print(f'ell_tx={ell_tx:.4f}')
    for L in [2.0,3.0,4.0,5.0]:
        rows=[]
        for si,seed in enumerate([8100,8101,8102]):
            u,v,N=gen2(L,rho,seed+int(L*10)); edges,layer,nl,h=stacked_edges(u,v)
            k=nl//2-1
            crossing=sum(1 for a,b in edges if set([layer[a],layer[b]])=={k,k+1})
            S=N; T=N+1; din=Dinic(N+2); INF=N+5
            for a,b in edges:
                din.add_edge(a,b,1); din.add_edge(b,a,1)  # undirected unit edge
            src=np.where(layer<=k)[0]; snk=np.where(layer>=k+1)[0]
            for a in src: din.add_edge(S,int(a),INF)
            for a in snk: din.add_edge(int(a),T,INF)
            mc=din.maxflow(S,T)
            rows.append(mc)
            print(f' L={L} seed={seed} N={N} layers={nl} mid={k} crossing_edges={crossing} mincut={mc} cut/(L/ell_tx)={mc/(L/ell_tx):.3f}')
        rows=np.array(rows,float)
        print(f' -> L={L}: mean_mincut={rows.mean():.2f} +- {rows.std(ddof=1):.2f}; coeff_spacetime={rows.mean()/(L/ell_tx):.3f}')

# ===== phase8_all.py =====
if False:  # archived verbatim: phase8_all.py
    import numpy as np
    from scipy.spatial import cKDTree

    print('=== A. BW velocity convergence vs packet width (XX, L=240) ===')
    def xx_K(N,L):
        start=(N-L)//2
        H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
        ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
        A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        return V@np.diag(np.log((1-nuc)/nuc))@V.T

    N=1200; L=240; K=xx_K(N,L); evals,V=np.linalg.eigh(K)
    R=L/2; xs=np.arange(L)-(L-1)/2; j0=L//2; x0=xs[j0]
    print(f' pi*R={np.pi*R:.2f}')
    for D in [1,5,11,21,41,81,159,239]:
        v=0.0
        for d in range(1,D+1,2):
            if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
        print(f'  kernel velocity D<={D}: {v:.2f} ratio_to_piR={v/(np.pi*R):.3f}')
    for sigma in [4.0,7.0,10.0,15.0,20.0]:
        psi0=np.exp(-(xs-x0)**2/(2*sigma*sigma))*np.exp(1j*(np.pi/2)*np.arange(L)); psi0/=np.linalg.norm(psi0)
        coeff=V.T@psi0; tau=0.02
        psi=V@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p/=p.sum(); mean=float(np.sum(p*xs))
        vel=abs(mean-x0)/tau; xi=np.pi*(R*R-x0*x0)/R
        print(f'  sigma={sigma:.0f}: initial velocity={vel:.2f} ratio_to_xi={vel/xi:.3f}')

    print('\n=== B. Homology plateau under coarse-graining (2D, thinning) ===')
    class BITMax:
        def __init__(self,n): self.n=n; self.a=[0]*(n+1)
        def query(self,i):
            if i<0: return 0
            i+=1; r=0
            while i>0:
                if self.a[i]>r: r=self.a[i]
                i-=i&-i
            return r
        def update(self,i,val):
            i+=1
            while i<=self.n:
                if val>self.a[i]: self.a[i]=val
                i+=i&-i

    def heights_longest(u,v):
        comp={val:i for i,val in enumerate(np.unique(v))}; bit=BITMax(len(comp)); h=np.empty(len(u),dtype=int); N=len(u); i=0
        while i<N:
            j=i
            while j<N and u[j]==u[i]: j+=1
            vals=[]
            for k in range(i,j):
                cur=bit.query(comp[v[k]])+1; h[k]=cur; vals.append((comp[v[k]],cur))
            for idx,val in vals: bit.update(idx,val)
            i=j
        return h

    def gf2_rank(cols):
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c^=basis[p]
                else: basis[p]=c; rank+=1; break
        return rank

    def homology_from_U(U):
        M=len(U); parent=list(range(M))
        def find(z):
            while parent[z]!=z:
                parent[z]=parent[parent[z]]; z=parent[z]
            return z
        edges=[]; eidx={}
        for i in range(M):
            for j in range(i+1,M):
                if U[i]&U[j]:
                    eidx[(i,j)]=len(edges); edges.append((i,j)); ri,rj=find(i),find(j)
                    if ri!=rj: parent[rj]=ri
        b0=len(set(find(i) for i in range(M))); E=len(edges)
        if E==M*(M-1)//2: return b0,0,E
        cols=[]
        for i in range(M):
            for j in range(i+1,M):
                if (i,j) not in eidx: continue
                for k in range(j+1,M):
                    if (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
                        cm=0
                        for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
                        cols.append(cm)
        return b0,E-M+b0-gf2_rank(cols),E

    def gen2(L,rho,seed):
        r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
        idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy(),N

    L0=3.5; u0,v0,N0=gen2(L0,120.0,902)
    for pkeep in [1.0,0.5,0.25]:
        r=np.random.default_rng(4242); mask=r.random(N0)<pkeep
        u=u0[mask]; v=v0[mask]; N=len(u)
        # ensure sorted by u (subset of sorted array preserves)
        h=heights_longest(u,v); s=u+v
        band=np.where(np.abs(s-L0)<0.08)[0]; band=band[np.argsort(u[band])]
        A=[]; lastv=np.inf
        for pp in band:
            if v[pp]<lastv: A.append(int(pp)); lastv=v[pp]
        if len(A)>48:
            pick=np.linspace(0,len(A)-1,48).round().astype(int); A=[A[i] for i in sorted(set(pick))]
        A=np.array(A)
        def le(p,q): return (u[p]<=u[q]) and (v[p]<=v[q])
        distA=np.full(N,10**9)
        for a in A:
            comp=((u<=u[a])&(v<=v[a]))|((u>=u[a])&(v>=v[a])); d=np.abs(h-h[a]); distA[comp]=np.minimum(distA[comp],d[comp])
        out=[]
        for rr in [0,1,2,4,8,16]:
            thick=np.where(distA<=rr)[0]; pos={int(p):i for i,p in enumerate(thick)}; U=[]
            for a in A:
                m=0
                for pp in thick:
                    if le(pp,a) or le(a,pp): m|=(1<<pos[int(pp)])
                U.append(m)
            b0,b1,E=homology_from_U(U); out.append((rr,b0,b1))
        onset=[rr for rr,b0,b1 in out if b0==1]
        print(f' keep={pkeep}: N={N} antichain={len(A)} onset_r={onset[0] if onset else None} detail={out}')

    print('\n=== C. 4D ball-boundary link count (stacked graph) ===')
    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def heights_4d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        return H

    T=5.0; rho4=70.0; P,N=gen4(T,rho4,8300); H=heights_4d(P)
    ell=rho4**-0.25; nl=int(H.max())+1; kmid=nl//2
    print(f' T={T} N={N} hmax={nl} ell={ell:.3f} midlayer={kmid}')
    # subset: layers kmid-1..kmid+1
    subset=np.where(np.abs(H-kmid)<=1)[0]
    pos_in={int(g):i for i,g in enumerate(subset)}
    coords=P[subset,1:]; layers=H[subset]
    edges=set()
    # spatial kNN within each layer
    for lev in [kmid-1,kmid,kmid+1]:
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        tree=cKDTree(coords[idxs]); dist,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
        for ii,row in enumerate(ind):
            for jj in row:
                a,b=int(idxs[ii]),int(idxs[jj])
                if a!=b: edges.add((min(a,b),max(a,b)))
    # temporal nearest between consecutive layers
    for lev in [kmid-1,kmid]:
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
        if len(A)==0 or len(B)==0: continue
        treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
        for ii,p in enumerate(A): q=B[nn[ii]]; edges.add((int(min(p,q)),int(max(p,q))))
        treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
        for ii,p in enumerate(B): q=A[nn[ii]]; edges.add((int(min(p,q)),int(max(p,q))))
    edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
    print(f' subset points={len(subset)} edges={len(edges)}')
    counts=[]
    for rball in [0.5,0.8,1.1,1.4]:
        inside=rad<=rball
        c=sum(1 for a,b in edges if inside[a]!=inside[b]); counts.append((rball,c))
        area=4*np.pi*rball*rball
        print(f'  r={rball}: boundary_edges={c} coeff_vs_area/ell^2={c/(area/ell**2):.4f}')
    rs=np.array([c[0] for c in counts]); cs=np.array([c[1] for c in counts],float)
    print(f' fit slope logcount vs logr = {np.polyfit(np.log(rs),np.log(cs),1)[0]:.3f} (expect 2 for area law)')

# ===== phase8_lorentz2d.py =====
if False:  # archived verbatim: phase8_lorentz2d.py
    import numpy as np

    print('=== A. pi-flux Dirac dispersion isotropy near (pi/2,pi/2) ===')
    # E(k)=2*sqrt(cos^2 kx + cos^2 ky); Dirac points cos=0. Velocity = |dE/dq| along ray q.
    for deg in [0,30,45,60,90]:
        th=np.deg2rad(deg); vals=[]
        for q in [0.05,0.1,0.2]:
            kx=np.pi/2+q*np.cos(th); ky=np.pi/2+q*np.sin(th)
            E=2*np.sqrt(np.cos(kx)**2+np.cos(ky)**2); vals.append(E/q)
        print(f' theta={deg:2d}: v(q=.05,.1,.2)={vals[0]:.5f},{vals[1]:.5f},{vals[2]:.5f} (expect ->2)')

    print('\n=== B. Half-plane modular Hamiltonian, pi-flux lattice ===')
    Lx=24; Ly=16; N=Lx*Ly
    def site(x,y): return y*Lx+x
    H=np.zeros((N,N),dtype=complex)
    for y in range(Ly):
        for x in range(Lx):
            i=site(x,y)
            if x+1<Lx:
                j=site(x+1,y); H[i,j]=H[j,i]=-1.0
            if y+1<Ly:
                j=site(x,y+1); sign=(1.0 if x%2==0 else -1.0); H[i,j]=H[j,i]=-sign
    evals,evecs=np.linalg.eigh(H)
    # fill lower half (negative energies; if zeros, lowest N//2)
    occ=evecs[:,:N//2]
    C=occ@occ.conj().T
    A=[site(x,y) for x in range(Lx//2) for y in range(Ly)]
    A=np.array(A); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-12,1-1e-12)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.conj().T
    K=np.real_if_close(K).real if np.max(np.abs(K.imag))<1e-8 else K
    pos={int(s):i for i,s in enumerate(A)}
    coords=np.array([(s%Lx,s//Lx) for s in A],dtype=float)
    # bond profile in x: average |K| for bonds (x,y)-(x+1,y), x=0..10; depth d=11-x (1=nearest boundary)
    print(' x-bond |K| vs depth from entangling boundary (d=1 nearest):')
    prof=[]
    for x in range(Lx//2-1):
        vals=[]
        for y in range(Ly):
            i=pos[site(x,y)]; j=pos[site(x+1,y)]; vals.append(abs(K[i,j]))
        d=(Lx//2-1)-x; prof.append((d,float(np.mean(vals))))
    for d,v in sorted(prof): print(f'  d={d:2d}: mean|Kx|={v:.4f}')
    ds=np.array([p[0] for p in prof],float); vs=np.array([p[1] for p in prof],float)
    order=np.argsort(ds); slope=np.polyfit(ds[order],vs[order],1)[0]
    print(f' linear fit slope vs depth: {slope:.4f} (boost weight ~ linear in depth if BW holds)')
    # locality by separation
    print(' locality by separation:')
    dist=np.sqrt(np.sum((coords[:,None,:]-coords[None,:,:])**2,axis=2))
    for rlo,rhi in [(0.9,1.1),(1.3,1.5),(1.9,2.1),(2.7,3.3),(4.5,5.5),(7,9)]:
        m=(dist>=rlo)&(dist<=rhi)
        print(f'  r~{(rlo+rhi)/2:.1f}: mean|K|={np.mean(np.abs(K[m])):.5f} max={np.max(np.abs(K[m])):.5f} npairs={np.count_nonzero(m)}')
    print(f' diag K mean={np.mean(np.diag(K)):.4f} maxabs={np.max(np.abs(np.diag(K))):.4f}')

# ===== phase9_all.py =====
if False:  # archived verbatim: phase9_all.py
    import numpy as np, sys
    from scipy.spatial import cKDTree
    sys.setrecursionlimit(100000)

    print('=== A. BW velocity scaling collapse vs sigma/R (XX) ===')
    N=1000
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    for L in [80,120,240]:
        start=(N-L)//2; A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
        nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
        K=V@np.diag(np.log((1-nuc)/nuc))@V.T
        evals,Vk=np.linalg.eigh(K)
        R=L/2; xs=np.arange(L)-(L-1)/2; j0=L//2; x0=xs[j0]; xi=np.pi*(R*R-x0*x0)/R
        print(f' L={L} R={R:.0f} xi(center)={xi:.1f}')
        for frac in [0.05,0.10,0.175,0.25]:
            sigma=frac*R
            psi0=np.exp(-(xs-x0)**2/(2*sigma*sigma))*np.exp(1j*(np.pi/2)*np.arange(L)); psi0/=np.linalg.norm(psi0)
            coeff=Vk.T@psi0; tau=0.02
            psi=Vk@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p/=p.sum(); mean=float(np.sum(p*xs))
            vel=abs(mean-x0)/tau
            print(f'  sigma/R={frac:.3f} sigma={sigma:.1f} velocity_ratio={vel/xi:.3f}')

    print('\n=== B. 4D ball-boundary min-cut (stacked subset graph) ===')
    def gen4(T,rho,seed):
        r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
        while got<Nt:
            m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
            rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
            block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
        P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

    def heights_4d(P):
        N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
        for i in range(N):
            if i==0: H[i]=1; continue
            d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
            H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
        return H

    class Dinic:
        def __init__(self,n): self.n=n; self.g=[[] for _ in range(n)]
        def add_edge(self,fr,to,cap):
            fwd=[to,cap,None]; rev=[fr,0,fwd]; fwd[2]=rev; self.g[fr].append(fwd); self.g[to].append(rev)
        def bfs(self,s,t):
            self.level=[-1]*self.n; q=[s]; self.level[s]=0
            for v in q:
                for to,cap,rev in self.g[v]:
                    if cap>0 and self.level[to]<0: self.level[to]=self.level[v]+1; q.append(to)
            return self.level[t]>=0
        def dfs(self,v,t,f):
            if v==t: return f
            for i in range(self.it[v],len(self.g[v])):
                self.it[v]=i; e=self.g[v][i]; to,cap,rev=e
                if cap>0 and self.level[v]<self.level[to]:
                    ret=self.dfs(to,t,f if f<cap else cap)
                    if ret: e[1]-=ret; rev[1]+=ret; return ret
            return 0
        def maxflow(self,s,t):
            flow=0
            while self.bfs(s,t):
                self.it=[0]*self.n
                while True:
                    f=self.dfs(s,t,10**9)
                    if not f: break
                    flow+=f
            return flow

    T=5.0; rho4=70.0; P,N=gen4(T,rho4,8300); H=heights_4d(P); ell=rho4**-0.25
    nl=int(H.max())+1; kmid=nl//2
    subset=np.where(np.abs(H-kmid)<=1)[0]; coords=P[subset,1:]; layers=H[subset]; M=len(subset)
    edges=set()
    for lev in [kmid-1,kmid,kmid+1]:
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        tree=cKDTree(coords[idxs]); _,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
        for ii,row in enumerate(ind):
            for jj in row:
                a,b=int(idxs[ii]),int(idxs[jj])
                if a!=b: edges.add((min(a,b),max(a,b)))
    for lev in [kmid-1,kmid]:
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
        treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
        for ii,p in enumerate(A): q=int(B[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
        treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
        for ii,p in enumerate(B): q=int(A[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
    edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
    print(f' N={N} subset={M} edges={len(edges)} ell={ell:.3f}')
    for rball in [0.5,0.8,1.1,1.4]:
        inside=rad<=rball
        crossing=sum(1 for a,b in edges if inside[a]!=inside[b])
        S=M; TT=M+1; din=Dinic(M+2); INF=M+5
        for a,b in edges: din.add_edge(a,b,1); din.add_edge(b,a,1)
        for a in np.where(inside)[0]: din.add_edge(S,int(a),INF)
        for a in np.where(~inside)[0]: din.add_edge(int(a),TT,INF)
        mc=din.maxflow(S,TT); area=4*np.pi*rball*rball
        print(f'  r={rball}: crossing={crossing} mincut={mc} coeff_mincut_vs_area/ell2={mc/(area/ell**2):.4f}')

# ===== phase_eta.py =====
if False:  # archived verbatim: phase_eta.py
    import numpy as np
    from scipy.optimize import minimize_scalar, brentq

    # spins j = n/2, n=1,2,...
    n=np.arange(1,400)
    j=n/2
    deg=n+1
    s=np.sqrt(j*(j+1))  # a_j = 8*pi*gamma*lP^2 * s_j ; work in lP^2 units

    def eta_of_gamma(gamma):
        # maximise eta(lambda) = lam + lnZ(lambda)/<a>(lambda), lam in units 1/lP^2 (a in lP^2 units)
        a=8*np.pi*gamma*s
        def neg_eta(lam):
            if lam<=0: return 1e9
            # log-sum-exp stable
            lw=np.log(deg)-lam*a
            mx=lw.max(); w=np.exp(lw-mx); Z=np.exp(mx)*w.sum(); lnZ=mx+np.log(w.sum())
            amean=np.sum(w*a)/np.sum(w)
            return -(lam+lnZ/amean)
        # scan brackets then refine
        lams=np.logspace(-3,2,200)
        vals=[neg_eta(x) for x in lams]; i=int(np.argmin(vals))
        lo=lams[max(i-1,0)]; hi=lams[min(i+1,len(lams)-1)]
        res=minimize_scalar(neg_eta,bounds=(lo,hi),method='bounded',options={'xatol':1e-10})
        lam=res.x; lw=np.log(deg)-lam*a; mx=lw.max(); w=np.exp(lw-mx); lnZ=mx+np.log(w.sum()); amean=np.sum(w*a)/np.sum(w)
        p=w/w.sum()
        return -res.fun, lam, amean, p

    for gamma in [0.15,0.20,0.2375,0.25,0.274067,0.30,0.35]:
        eta,lam,amean,p=eta_of_gamma(gamma)
        top=np.argsort(p)[-3:][::-1]
        tops=[(float(j[t]),round(float(p[t]),3)) for t in top]
        print(f'gamma={gamma:.6f} eta_max={eta:.5f} (target 0.25) lam={lam:.4f} <a>/lP2={amean:.3f} top_spins={tops}')

    f=lambda g: eta_of_gamma(g)[0]-0.25
    groot=brentq(f,0.15,0.35,xtol=1e-8)
    eta,lam,amean,p=eta_of_gamma(groot)
    print(f'\nROOT gamma={groot:.6f} eta={eta:.6f} lambda={lam:.4f} <a>={amean:.3f} lP2')
    top=np.argsort(p)[-5:][::-1]
    print(' dominant spins:',[(float(j[t]),round(float(p[t]),4)) for t in top])
    # j=1/2 only analytic gamma
    print(f'j=1/2-only gamma = ln2/(pi*sqrt3) = {np.log(2)/(np.pi*np.sqrt(3)):.6f}')

# ===== mct_checks.py =====
if False:  # archived verbatim: mct_checks.py
    import numpy as np
    from scipy.linalg import expm, logm, fractional_matrix_power

    rng=np.random.default_rng(12345)
    I=np.eye(2,dtype=complex); X=np.array([[0,1],[1,0]],complex); Z=np.array([[1,0],[0,-1]],complex); Y=np.array([[0,-1j],[1j,0]],complex)

    def kron_many(ops):
        out=np.array([[1]],complex)
        for o in ops: out=np.kron(out,o)
        return out

    def op_at(o,i,n):
        return kron_many([o if j==i else I for j in range(n)])

    def tfising(n,J=1.0,h=0.7):
        d=2**n; H=np.zeros((d,d),complex)
        for i in range(n-1): H += -J*(op_at(Z,i,n)@op_at(Z,i+1,n))
        for i in range(n): H += -h*op_at(X,i,n)
        return H

    def entropy(rho):
        w=np.linalg.eigvalsh((rho+rho.conj().T)/2)
        w=w[w>1e-13]
        return float(-np.sum(w*np.log(w)))

    def ptrace_to_A(rho,n,na):
        # tensor factors are sites 0..n-1; A first na sites
        dB=2**(n-na); dA=2**na
        t=rho.reshape([2]*(2*n))
        # trace B sites na..n-1: axes pairs (site, site+n)
        # reshape to (A,B,A,B), trace B diagonal
        m=rho.reshape(dA,dB,dA,dB)
        return np.trace(m,axis1=1,axis2=3)

    # 1) Exact modular/material flow scaling for a Gibbs state
    n=5; d=2**n; H=tfising(n)
    beta=0.83; lam=0.37
    Zpart=np.trace(expm(-beta*H)); rho=expm(-beta*H)/Zpart
    # random Hermitian observable
    A=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); A=(A+A.conj().T)/2
    evals,evecs=np.linalg.eigh((rho+rho.conj().T)/2)
    rho_pow_p = evecs @ np.diag(evals**(1j*lam)) @ evecs.conj().T
    rho_pow_m = evecs @ np.diag(evals**(-1j*lam)) @ evecs.conj().T
    mod = rho_pow_p @ A @ rho_pow_m
    mat = expm(-1j*beta*lam*H) @ A @ expm(1j*beta*lam*H)
    print('1 modular scaling error:', float(np.linalg.norm(mod-mat)))

    # 2) Entanglement first law: delta S_A = Tr(delta rho_A K_A(beta0))
    n2=8; na=4; H2=tfising(n2); beta0=0.75; eps=1e-4
    def rho_beta(b):
        E=expm(-b*H2); return E/np.trace(E)
    rho0=rho_beta(beta0); rhoA0=ptrace_to_A(rho0,n2,na); rhoAp=ptrace_to_A(rho_beta(beta0+eps),n2,na); rhoAm=ptrace_to_A(rho_beta(beta0-eps),n2,na)
    KA=-logm(rhoA0)
    dS=(entropy(rhoAp)-entropy(rhoAm))/(2*eps)
    dKexpect=float(np.real(np.trace(((rhoAp-rhoAm)/(2*eps))@KA)))
    print('2 entanglement first law: dS/dbeta=',dS,' Tr(drhoA/dbeta K_A)=',dKexpect,' relerr=',abs(dS-dKexpect)/max(1,abs(dS)))
    print('   S_A=',entropy(rhoA0),' trace rhoA=',float(np.real(np.trace(rhoA0))))

    # Pauli locality content of K_A (weights by diameter of Pauli string support)
    paulis=[I,X,Y,Z]
    weights={}; weights_nonid={}; ident_w=0.0
    # transform KA to computational basis coefficients: c_P=Tr(K_A P)/4^{na}; squared weights sum
    for idx in range(4**na):
        tmp=idx; ops=[]
        for a in range(na):
            ops.append(paulis[tmp%4]); tmp//=4
        P=kron_many(ops)
        c=np.trace(KA@P)/(2**na); ww=abs(c)**2
        supp=[i for i,o in enumerate(ops) if not np.allclose(o,I)]
        diam=(max(supp)-min(supp)) if len(supp)>1 else 0
        weights[diam]=weights.get(diam,0)+ww
        if supp:
            weights_nonid[diam]=weights_nonid.get(diam,0)+ww
        else:
            ident_w=ww
    tot=sum(weights.values()); totn=sum(weights_nonid.values())
    print('2b modular Hamiltonian Pauli weight by diameter:', {k:round(float(v/tot),4) for k,v in sorted(weights.items())})
    print('2c identity weight fraction:',round(float(ident_w/tot),4),' nonidentity by diameter:', {k:round(float(v/totn),4) for k,v in sorted(weights_nonid.items())})

    # 3) Lieb-Robinson-style front: growth of commutator of X_0(t) with Z_j
    n3=8; H3=tfising(n3,J=1.0,h=0.55); d3=2**n3
    X0=op_at(X,0,n3)
    times=np.array([0,0.25,0.5,0.75,1.0,1.25,1.5,2.0])
    front={}
    for t in times:
        Xt=expm(1j*H3*t)@X0@expm(-1j*H3*t)  # Heisenberg convention
        vals=[]
        for j in range(n3):
            C=Xt@op_at(Z,j,n3)-op_at(Z,j,n3)@Xt
            # normalized Hilbert-Schmidt norm (operator norm computed too for j max maybe same scale)
            vals.append(float(np.linalg.norm(C)/d3))
        print(f'3 t={t:.2f} HS commutator profile:', ' '.join(f'{v:.3f}' for v in vals))

    # 4) Causal set in 2D Minkowski light-cone coords: order + count -> invariant interval info
    # u=t+x, v=t-x; order by both coordinates. tau^2 = du*dv for timelike pairs.
    N=2500; L=3.0; lam_density=N/(L*L)  # points per unit u-v area
    pts=rng.random((N,2))*L
    order=np.lexsort((pts[:,1],pts[:,0])); pts=pts[order]
    # prev counts for longest chain ending at i: LIS strict by u then v (ties negligible)
    prev=np.empty(N,dtype=int)
    for i in range(N):
        mask=(pts[:i,0]<=pts[i,0])&(pts[:i,1]<=pts[i,1])
        prev[i]=(np.max(prev[:i][mask])+1) if np.any(mask) else 1
    # sample timelike pairs with both separations >0.7
    pairs=[]
    while len(pairs)<250:
        i,j=rng.integers(0,N,2)
        if i==j: continue
        a,b=(i,j) if pts[i,0]<pts[j,0] else (j,i)
        du=pts[b,0]-pts[a,0]; dv=pts[b,1]-pts[a,1]
        if du>0.7 and dv>0.7: pairs.append((a,b,du,dv))
    ratios=[]; chainratios=[]; taus=[]; counts=[]; chains=[]
    for a,b,du,dv in pairs:
        inside=np.where((pts[:,0]>=pts[a,0])&(pts[:,0]<=pts[b,0])&(pts[:,1]>=pts[a,1])&(pts[:,1]<=pts[b,1]))[0]
        cnt=max(len(inside)-2,1)  # interior points
        expected=lam_density*du*dv
        ratios.append(cnt/expected); counts.append(cnt)
        # longest chain between endpoints from prev values is not directly constrained above by b except prev[b] paths may pass outside rectangle? Any chain to b is within both coords, ok.
        ch=prev[b]  # includes points up to b, starting max possibly <=a? previous coordinates >=? Chain points <=b but could start u<a while still <=b and >=? They need not be >=a in a chain from a to b unless dp restricted. Recompute on inside incl endpoints.
        sub=pts[inside]; pp=np.empty(len(sub),dtype=int)
        # endpoints need be first/last by coordinates; sort inside by u then v
        srt=np.lexsort((sub[:,1],sub[:,0])); sub=sub[srt]
        for ii in range(len(sub)):
            m=(sub[:ii,0]<=sub[ii,0])&(sub[:ii,1]<=sub[ii,1])
            pp[ii]=(np.max(pp[:ii][m])+1) if np.any(m) else 1
        ch=int(pp[-1])
        chains.append(ch); chainratios.append(ch/np.sqrt(cnt+2)); taus.append(np.sqrt(du*dv))
    ratios=np.array(ratios); chainratios=np.array(chainratios); taus=np.array(taus); counts=np.array(counts,float); chains=np.array(chains,float)
    print(f'4 causal interval count/expectation mean={ratios.mean():.3f} std={ratios.std():.3f}')
    print(f'4 longest-chain/sqrt(N_interval) mean={chainratios.mean():.3f} std={chainratios.std():.3f}')
    print(f'4 corr(tau,sqrt(count))={np.corrcoef(taus,np.sqrt(counts))[0,1]:.4f} corr(tau,longest_chain)={np.corrcoef(taus,chains)[0,1]:.4f}')

