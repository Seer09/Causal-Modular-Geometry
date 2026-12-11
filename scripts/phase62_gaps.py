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
