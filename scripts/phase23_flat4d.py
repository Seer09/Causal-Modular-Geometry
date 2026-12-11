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
