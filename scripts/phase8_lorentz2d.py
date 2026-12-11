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
