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
