import numpy as np

print('=== A. XX modular-flow geometry test (Bisognano-Wichmann trajectory) ===')
def xx_K(N,L):
    start=(N-L)//2
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.T
    return K

for (N,L) in [(800,80)]:
    K=xx_K(N,L); evals,V=np.linalg.eigh(K)
    R=L/2; xs=np.arange(L)-(L-1)/2
    j0=L//2; x0=xs[j0]
    e0=np.zeros(L); e0[j0]=1.0; coeff=V.T@e0
    print(f' N={N} L={L} R={R} start x0={x0}')
    print('  tau   <x>_lat   x_pred_cont   rms_width')
    for tau in [0,0.02,0.04,0.06,0.08,0.10,0.14,0.18,0.22,0.26,0.30]:
        psi=V@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p=p/p.sum()
        mean=float(np.sum(p*xs)); width=float(np.sqrt(np.sum(p*(xs-mean)**2)))
        pred=R*np.tanh(np.pi*tau+np.arctanh(x0/R))
        print(f'  {tau:4.2f}  {mean:9.3f}  {pred:11.3f}  {width:9.3f}')
    # kernel velocity at centre: t_d = K[j0, j0+d] (signed), v = -2 * sum_{odd d} d*t_d*sin(d*pi/2)
    print('  kernel velocity cumulative (centre row):')
    for D in [1,3,5,9,15,25,39]:
        v=0.0
        for d in range(1,D+1,2):
            if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
        print(f'   D<={D:2d}: v_mod={v:8.2f}   (continuum pi*R={np.pi*R:.2f})')
    # block-averaged bond profile vs parabolic beta
    off1=np.array([K[j,j+1] for j in range(L-1)])
    beta_site=np.pi*(R*R-xs*xs)/R; bb=(beta_site[:-1]+beta_site[1:])/2
    for b in [4,8,16]:
        nb=(L-1)//b; tb=[]; bbv=[]
        for i in range(nb):
            sl=slice(i*b,(i+1)*b); tb.append(-np.mean(off1[sl])); bbv.append(np.mean(bb[sl]))
        tb=np.array(tb); bbv=np.array(bbv); s=float(np.sum(tb*bbv)/np.sum(bbv*bbv)); pred=s*bbv
        resid=np.sqrt(np.mean((tb-pred)**2))/np.sqrt(np.mean(tb**2))
        print(f'  block b={b}: fit resid={resid:.3f}, tbar centre/edgeblock={tb[nb//2]/tb[0]:.2f} vs beta ratio={bbv[nb//2]/bbv[0]:.2f}')

print('\n=== B. Larger-T 4D longest chain (seed-averaged) ===')
def gen4(T,rho,seed):
    r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
    while got<Nt:
        m=8192; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

def chain_rel_4d(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
    for i in range(N):
        if i==0: Larr[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
        c=np.count_nonzero(m); rel+=int(c); Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
    return int(Larr.max()), rel/(N*(N-1)/2)

newpoints=[]
for (T,rho) in [(7.0,50.0),(8.0,25.0)]:
    Ls=[]; fr=[]; Ns=[]
    for sd in [5100,5101,5102,5103]:
        P,N=gen4(T,rho,sd+int(T*100)); Lc,f=chain_rel_4d(P); Ls.append(Lc); fr.append(f); Ns.append(N)
        print(f' T={T} rho={rho} seed={sd} N={N} longest={Lc} frac={f:.4f}')
    Lm=float(np.mean(Ls)); Nm=float(np.mean(Ns)); newpoints.append((Nm,Lm))
    print(f' -> T={T}: <L>={Lm:.2f} +- {np.std(Ls,ddof=1):.2f}, <N>={Nm:.0f}, L/N^1/4={Lm/Nm**0.25:.3f}, frac={np.mean(fr):.4f}')

prev=[(742,9.0),(2346,13.2),(5727,16.4),(11875,20.4)]
allpts=np.array(prev+newpoints,float)
slope,intercept=np.polyfit(np.log(allpts[:,0]),np.log(allpts[:,1]),1)
print(f' combined fit slope={slope:.3f} -> d={1/slope:.3f}')
for N,Lm in allpts: print(f'  N={N:.0f} <L>={Lm:.1f} L/N^1/4={Lm/N**0.25:.3f}')
