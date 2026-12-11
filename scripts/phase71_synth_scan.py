import numpy as np
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm, skewnorm

Tt=18.4; kappa=1.265; intercept=-0.957
axes=[np.arange(0,18.51,0.5),np.arange(-9.2,9.21,0.5),np.arange(-9.2,9.21,0.5),np.arange(-9.2,9.21,0.5)]
shape=[len(a) for a in axes]
tt,xx,yy,zz=np.meshgrid(axes[0],axes[1],axes[2],axes[3],indexing='ij')
rad=np.sqrt(xx**2+yy**2+zz**2); inside=(rad<=np.minimum(tt,Tt-tt))
ks=[2*np.pi*np.fft.fftfreq(n,d=0.5) for n in shape]
K2=(ks[0][:,None,None,None]**2+ks[1][None,:,None,None]**2+ks[2][None,None,:,None]**2+ks[3][None,None,None,:]**2)

def make_field(rng,Lc,sigma_h,skew=False):
    white=rng.normal(size=shape)
    F=np.fft.fftn(white)
    field=np.real(np.fft.ifftn(F*np.exp(-(K2*Lc**2)/4.0)))
    field=field*(sigma_h/field[inside].std())
    if skew:
        u=norm.cdf(field/sigma_h)
        u=np.clip(u,1e-9,1-1e-9)
        tr=skewnorm.ppf(u,a=1.2)
        tr=tr-(tr[inside].mean()); tr=tr*(sigma_h/tr[inside].std())
        field=tr
    return RegularGridInterpolator(axes,field,bounds_error=False,fill_value=0.0)

def sample_slab(n,rng):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; tt2=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt2,Tt-tt2); keep=rad2<=lim*lim
        PP=np.column_stack([tt2[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
        pts.append(PP[(tau>=7.0)&(tau<11.0)])
    return np.vstack(pts)[:n]

rng_pos=np.random.default_rng(999)
Ppts=sample_slab(2000,rng_pos); Qpts=sample_slab(2000,rng_pos)
tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
rball=4.91; area=4*np.pi*rball**2
def topcap(tau0):
    rmax=(Tt**2-tau0**2)/(2*Tt)
    val,_=quad(lambda r:4*np.pi*r*r*((Tt-r)-np.sqrt(tau0**2+r*r)),0,rmax)
    return val
Vslab=topcap(7.0)-topcap(11.0)

def palm_coeff(interp):
    hP=np.rint(kappa*tauP+intercept+interp(Ppts)).astype(int)
    hQ=np.rint(kappa*tauQ+intercept+interp(Qpts)).astype(int)
    total=0.0; cntp=0
    for i0 in range(0,len(Ppts),250):
        P=Ppts[i0:i0+250]; h1=hP[i0:i0+250]; rP=radP[i0:i0+250]
        dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau2=dt*dt-dsp*dsp
        comp=dtau2>=0; dh=hQ[None,:]-h1[:,None]
        cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
        w=np.where(comp&(dh==1),cross,0.0)
        total+=w.sum(); cntp+=w.size
    Ctot=(Vslab**2/area)*(total/cntp)
    return Ctot/(kappa*4.0)

for (sigma_h,Lc,skew) in [(0.6,2.5,False),(0.6,2.5,True),(0.5,2.5,False),(0.7,2.5,False),(0.6,1.5,False),(0.6,4.0,False)]:
    rng=np.random.default_rng(777)
    interp=make_field(rng,Lc,sigma_h,skew)
    print(f'sigma={sigma_h} Lc={Lc} skew={skew}: C1/interface={palm_coeff(interp):.3f} (direct ~1.93-2.03)')
