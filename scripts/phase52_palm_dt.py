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
