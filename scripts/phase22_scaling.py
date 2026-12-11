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
