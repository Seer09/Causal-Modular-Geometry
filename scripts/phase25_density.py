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
