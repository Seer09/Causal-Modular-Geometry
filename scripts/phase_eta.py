import numpy as np
from scipy.optimize import minimize_scalar, brentq

# spins j = n/2, n=1,2,...
n=np.arange(1,400)
j=n/2
deg=n+1
s=np.sqrt(j*(j+1))  # a_j = 8*pi*gamma*lP^2 * s_j ; work in lP^2 units

def eta_of_gamma(gamma):
    # maximise eta(lambda) = lam + lnZ(lambda)/<a>(lambda), lam in units 1/lP^2 (a in lP^2 units)
    a=8*np.pi*gamma*s
    def neg_eta(lam):
        if lam<=0: return 1e9
        # log-sum-exp stable
        lw=np.log(deg)-lam*a
        mx=lw.max(); w=np.exp(lw-mx); Z=np.exp(mx)*w.sum(); lnZ=mx+np.log(w.sum())
        amean=np.sum(w*a)/np.sum(w)
        return -(lam+lnZ/amean)
    # scan brackets then refine
    lams=np.logspace(-3,2,200)
    vals=[neg_eta(x) for x in lams]; i=int(np.argmin(vals))
    lo=lams[max(i-1,0)]; hi=lams[min(i+1,len(lams)-1)]
    res=minimize_scalar(neg_eta,bounds=(lo,hi),method='bounded',options={'xatol':1e-10})
    lam=res.x; lw=np.log(deg)-lam*a; mx=lw.max(); w=np.exp(lw-mx); lnZ=mx+np.log(w.sum()); amean=np.sum(w*a)/np.sum(w)
    p=w/w.sum()
    return -res.fun, lam, amean, p

for gamma in [0.15,0.20,0.2375,0.25,0.274067,0.30,0.35]:
    eta,lam,amean,p=eta_of_gamma(gamma)
    top=np.argsort(p)[-3:][::-1]
    tops=[(float(j[t]),round(float(p[t]),3)) for t in top]
    print(f'gamma={gamma:.6f} eta_max={eta:.5f} (target 0.25) lam={lam:.4f} <a>/lP2={amean:.3f} top_spins={tops}')

f=lambda g: eta_of_gamma(g)[0]-0.25
groot=brentq(f,0.15,0.35,xtol=1e-8)
eta,lam,amean,p=eta_of_gamma(groot)
print(f'\nROOT gamma={groot:.6f} eta={eta:.6f} lambda={lam:.4f} <a>={amean:.3f} lP2')
top=np.argsort(p)[-5:][::-1]
print(' dominant spins:',[(float(j[t]),round(float(p[t]),4)) for t in top])
# j=1/2 only analytic gamma
print(f'j=1/2-only gamma = ln2/(pi*sqrt3) = {np.log(2)/(np.pi*np.sqrt(3)):.6f}')
