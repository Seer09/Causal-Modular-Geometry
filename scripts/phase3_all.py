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
