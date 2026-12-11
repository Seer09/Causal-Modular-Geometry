import numpy as np
from scipy.stats import norm

rng=np.random.default_rng(123)
NS=2000000
kappa=1.35; sigma=0.60

def estimate(model,Tmax):
    tot=0.0; cnt=0
    for _ in range(10):
        n=NS//10
        dt=rng.random(n)*Tmax
        # uniform in ball radius dt: radius = dt*u^(1/3), random direction
        u=rng.random(n); rad=dt*u**(1/3)
        # random unit vectors
        z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
        dxvec=z*rad[:,None]
        dsp=rad; dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0))
        if model=='flat':
            mu=kappa*dt
        else:
            mu=kappa*dtau
        s=np.sqrt(2)*sigma
        P=norm.cdf((1.5-mu)/s)-norm.cdf((0.5-mu)/s)
        void=np.exp(-np.pi*dtau**4/24.0)
        vol=(4*np.pi/3)*dt**3
        vals=Tmax*vol*np.abs(dxvec[:,0])*P*void
        tot+=vals.sum(); cnt+=n
    return tot/cnt

for model,Tmax in [('flat',6.0),('diamond',10.0)]:
    est=estimate(model,Tmax)
    print(f'{model}: Palm integral estimate C1 = {est:.3f} (measured: flat~1.42, diamond~2.0)')
