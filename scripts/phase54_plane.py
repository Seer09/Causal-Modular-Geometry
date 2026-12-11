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
