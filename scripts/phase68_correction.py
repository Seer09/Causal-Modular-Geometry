import numpy as np
from scipy.integrate import quad

T=18.4
def topcap(tau0):
    rmax=(T*T-tau0*tau0)/(2*T)
    val,_=quad(lambda r:4*np.pi*r*r*((T-r)-np.sqrt(tau0*tau0+r*r)),0,rmax)
    return val

def shell_vol(t1,t2):
    return topcap(t1)-topcap(t2)

V1c=shell_vol(8.5,9.5); V2c=shell_vol(9.5,10.5)
V1w=np.pi*(9.5**4-8.5**4)/24; V2w=np.pi*(10.5**4-9.5**4)/24
corr=(V1c*V2c)/(V1w*V2w)
print(f'V1 correct={V1c:.1f} (wrong {V1w:.1f}); V2 correct={V2c:.1f} (wrong {V2w:.1f}); correction factor={corr:.3f}')
area=4*np.pi*4.91**2
for name,mean_w in [('phase37 Gaussian',0.000200),('phase42 joint cond',0.000258),('phase58 all-pairs',0.000238)]:
    C1=(V1c*V2c/area)*mean_w
    print(f'{name}: mean_w={mean_w} corrected C1 per interface={C1:.3f} (direct ~1.93)')
