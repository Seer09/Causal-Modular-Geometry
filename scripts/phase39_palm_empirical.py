import numpy as np

# empirical P(dh=1 | comparable, dtau/ell bin) from Phase 38 (flat box)
centers=np.array([0.25,0.75,1.25,1.75,2.5]); vals=np.array([0.435,0.308,0.127,0.031,0.0])
def Pemp(dtau):
    return np.interp(dtau,centers,vals,left=vals[0],right=0.0)

print('=== Flat Palm integral with empirical P(dh=1|dtau), no void factor ===')
rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; tot=0.0; cnt=0
for _ in range(10):
    n=NS//10
    dt=rng.random(n)*Tmax
    u=rng.random(n); rad=dt*u**(1/3)
    z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
    dxvec=z*rad[:,None]
    dtau=np.sqrt(np.maximum(dt*dt-rad*rad,0.0))
    vol=(4*np.pi/3)*dt**3
    tot+=np.sum(Tmax*vol*np.abs(dxvec[:,0])*Pemp(dtau)); cnt+=n
print(f' flat C1 estimate = {tot/cnt:.3f} (measured direct ~1.42)')

print('\n=== Diamond shell Palm with empirical P(dh=1|dtau_pq), no void/Gaussian ===')
T=18.4
def sample_shell(tau_lo,tau_hi,n,rng):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; t=rng.random(m)*T; xyz=(rng.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        P=np.column_stack([t[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(P[:,0]**2-np.sum(P[:,1:]**2,axis=1),0.0))
        pts.append(P[(tau>=tau_lo)&(tau<tau_hi)])
    return np.vstack(pts)[:n]

rng=np.random.default_rng(4242)
Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
rball=4.91; area=4*np.pi*rball**2; total=0.0; cnt=0
for i0 in range(0,len(Ppts),250):
    P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]
    dt=Qpts[None,:,0]-P[:,None,0]
    dx=Qpts[None,:,1:]-P[:,None,1:]
    dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau2=dt*dt-dsp*dsp
    comp=dtau2>=0; dtau=np.sqrt(np.maximum(dtau2,0.0))
    cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
    w=np.where(comp,Pemp(dtau)*cross,0.0)
    total+=w.sum(); cnt+=w.size
mean_w=total/cnt; Ctot=(V1*V2/area)*mean_w
print(f' shell volumes V1={V1:.1f} V2={V2:.1f} mean_w={mean_w:.6f}')
print(f' diamond Palm C1 total={Ctot:.3f} per interface={Ctot/2:.3f} (measured direct ~1.93/interface)')
