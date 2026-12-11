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
