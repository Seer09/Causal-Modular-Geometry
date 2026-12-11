import numpy as np
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator

rng=np.random.default_rng(777)
Tt=18.4; ell=1.0; kappa=1.265; intercept=-0.957; sigma_h=0.60; Lc=2.5
# Gaussian random field xi on grid (ell units), correlation length Lc
axes=[np.arange(0,18.51,0.5),np.arange(-9.2,9.21,0.5),np.arange(-9.2,9.21,0.5),np.arange(-9.2,9.21,0.5)]
shape=[len(a) for a in axes]
white=rng.normal(size=shape)
F=np.fft.fftn(white)
ks=[2*np.pi*np.fft.fftfreq(n,d=0.5) for n in shape]
K2=(ks[0][:,None,None,None]**2+ks[1][None,:,None,None]**2+ks[2][None,None,:,None]**2+ks[3][None,None,None,:]**2)
filt=np.exp(-(K2*Lc**2)/4.0)
field=np.real(np.fft.ifftn(F*filt))
# normalize std over diamond-interior grid points to sigma_h
tt,xx,yy,zz=np.meshgrid(axes[0],axes[1],axes[2],axes[3],indexing='ij')
rad=np.sqrt(xx**2+yy**2+zz**2); inside=(rad<=np.minimum(tt,Tt-tt))
field=field*(sigma_h/field[inside].std())
interp=RegularGridInterpolator(axes,field,bounds_error=False,fill_value=0.0)

def sample_slab(n):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; tt2=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt2,Tt-tt2); keep=rad2<=lim*lim
        PP=np.column_stack([tt2[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
        pts.append(PP[(tau>=7.0)&(tau<11.0)])
    return np.vstack(pts)[:n]

def synth_h(Pt):
    tau=np.sqrt(np.maximum(Pt[:,0]**2-np.sum(Pt[:,1:]**2,axis=1),0.0))
    xi=interp(Pt)
    return np.rint(kappa*tau+intercept+xi).astype(int),tau

Ppts=sample_slab(2000); Qpts=sample_slab(2000)
hP,tauP=synth_h(Ppts); hQ,tauQ=synth_h(Qpts)
radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
rball=4.91; total=0.0; cntp=0
for i0 in range(0,len(Ppts),250):
    P=Ppts[i0:i0+250]; h1=hP[i0:i0+250]; rP=radP[i0:i0+250]
    dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
    dsp=np.sqrt(np.sum(dx*dx,axis=2)); comp=(dt*dt)>=dsp*dsp
    dh=hQ[None,:]-h1[:,None]
    cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
    w=np.where(comp&(dh==1),cross,0.0)
    total+=w.sum(); cntp+=w.size
mean_w=total/cntp
def topcap(tau0):
    rmax=(Tt**2-tau0**2)/(2*Tt)
    val,_=quad(lambda r:4*np.pi*r*r*((Tt-r)-np.sqrt(tau0**2+r*r)),0,rmax)
    return val
Vslab=topcap(7.0)-topcap(11.0); area=4*np.pi*rball**2
Ctot=(Vslab**2/area)*mean_w; per=Ctot/(kappa*4.0)
print(f'Vslab={Vslab:.1f} mean_w={mean_w:.7f}')
print(f'synthetic-height Palm: total coeff={Ctot:.3f} per-interface={per:.3f} (direct ~1.93-2.03)')
