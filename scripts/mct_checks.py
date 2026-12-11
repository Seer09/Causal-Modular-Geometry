import numpy as np
from scipy.linalg import expm, logm, fractional_matrix_power

rng=np.random.default_rng(12345)
I=np.eye(2,dtype=complex); X=np.array([[0,1],[1,0]],complex); Z=np.array([[1,0],[0,-1]],complex); Y=np.array([[0,-1j],[1j,0]],complex)

def kron_many(ops):
    out=np.array([[1]],complex)
    for o in ops: out=np.kron(out,o)
    return out

def op_at(o,i,n):
    return kron_many([o if j==i else I for j in range(n)])

def tfising(n,J=1.0,h=0.7):
    d=2**n; H=np.zeros((d,d),complex)
    for i in range(n-1): H += -J*(op_at(Z,i,n)@op_at(Z,i+1,n))
    for i in range(n): H += -h*op_at(X,i,n)
    return H

def entropy(rho):
    w=np.linalg.eigvalsh((rho+rho.conj().T)/2)
    w=w[w>1e-13]
    return float(-np.sum(w*np.log(w)))

def ptrace_to_A(rho,n,na):
    # tensor factors are sites 0..n-1; A first na sites
    dB=2**(n-na); dA=2**na
    t=rho.reshape([2]*(2*n))
    # trace B sites na..n-1: axes pairs (site, site+n)
    # reshape to (A,B,A,B), trace B diagonal
    m=rho.reshape(dA,dB,dA,dB)
    return np.trace(m,axis1=1,axis2=3)

# 1) Exact modular/material flow scaling for a Gibbs state
n=5; d=2**n; H=tfising(n)
beta=0.83; lam=0.37
Zpart=np.trace(expm(-beta*H)); rho=expm(-beta*H)/Zpart
# random Hermitian observable
A=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); A=(A+A.conj().T)/2
evals,evecs=np.linalg.eigh((rho+rho.conj().T)/2)
rho_pow_p = evecs @ np.diag(evals**(1j*lam)) @ evecs.conj().T
rho_pow_m = evecs @ np.diag(evals**(-1j*lam)) @ evecs.conj().T
mod = rho_pow_p @ A @ rho_pow_m
mat = expm(-1j*beta*lam*H) @ A @ expm(1j*beta*lam*H)
print('1 modular scaling error:', float(np.linalg.norm(mod-mat)))

# 2) Entanglement first law: delta S_A = Tr(delta rho_A K_A(beta0))
n2=8; na=4; H2=tfising(n2); beta0=0.75; eps=1e-4
def rho_beta(b):
    E=expm(-b*H2); return E/np.trace(E)
rho0=rho_beta(beta0); rhoA0=ptrace_to_A(rho0,n2,na); rhoAp=ptrace_to_A(rho_beta(beta0+eps),n2,na); rhoAm=ptrace_to_A(rho_beta(beta0-eps),n2,na)
KA=-logm(rhoA0)
dS=(entropy(rhoAp)-entropy(rhoAm))/(2*eps)
dKexpect=float(np.real(np.trace(((rhoAp-rhoAm)/(2*eps))@KA)))
print('2 entanglement first law: dS/dbeta=',dS,' Tr(drhoA/dbeta K_A)=',dKexpect,' relerr=',abs(dS-dKexpect)/max(1,abs(dS)))
print('   S_A=',entropy(rhoA0),' trace rhoA=',float(np.real(np.trace(rhoA0))))

# Pauli locality content of K_A (weights by diameter of Pauli string support)
paulis=[I,X,Y,Z]
weights={}; weights_nonid={}; ident_w=0.0
# transform KA to computational basis coefficients: c_P=Tr(K_A P)/4^{na}; squared weights sum
for idx in range(4**na):
    tmp=idx; ops=[]
    for a in range(na):
        ops.append(paulis[tmp%4]); tmp//=4
    P=kron_many(ops)
    c=np.trace(KA@P)/(2**na); ww=abs(c)**2
    supp=[i for i,o in enumerate(ops) if not np.allclose(o,I)]
    diam=(max(supp)-min(supp)) if len(supp)>1 else 0
    weights[diam]=weights.get(diam,0)+ww
    if supp:
        weights_nonid[diam]=weights_nonid.get(diam,0)+ww
    else:
        ident_w=ww
tot=sum(weights.values()); totn=sum(weights_nonid.values())
print('2b modular Hamiltonian Pauli weight by diameter:', {k:round(float(v/tot),4) for k,v in sorted(weights.items())})
print('2c identity weight fraction:',round(float(ident_w/tot),4),' nonidentity by diameter:', {k:round(float(v/totn),4) for k,v in sorted(weights_nonid.items())})

# 3) Lieb-Robinson-style front: growth of commutator of X_0(t) with Z_j
n3=8; H3=tfising(n3,J=1.0,h=0.55); d3=2**n3
X0=op_at(X,0,n3)
times=np.array([0,0.25,0.5,0.75,1.0,1.25,1.5,2.0])
front={}
for t in times:
    Xt=expm(1j*H3*t)@X0@expm(-1j*H3*t)  # Heisenberg convention
    vals=[]
    for j in range(n3):
        C=Xt@op_at(Z,j,n3)-op_at(Z,j,n3)@Xt
        # normalized Hilbert-Schmidt norm (operator norm computed too for j max maybe same scale)
        vals.append(float(np.linalg.norm(C)/d3))
    print(f'3 t={t:.2f} HS commutator profile:', ' '.join(f'{v:.3f}' for v in vals))

# 4) Causal set in 2D Minkowski light-cone coords: order + count -> invariant interval info
# u=t+x, v=t-x; order by both coordinates. tau^2 = du*dv for timelike pairs.
N=2500; L=3.0; lam_density=N/(L*L)  # points per unit u-v area
pts=rng.random((N,2))*L
order=np.lexsort((pts[:,1],pts[:,0])); pts=pts[order]
# prev counts for longest chain ending at i: LIS strict by u then v (ties negligible)
prev=np.empty(N,dtype=int)
for i in range(N):
    mask=(pts[:i,0]<=pts[i,0])&(pts[:i,1]<=pts[i,1])
    prev[i]=(np.max(prev[:i][mask])+1) if np.any(mask) else 1
# sample timelike pairs with both separations >0.7
pairs=[]
while len(pairs)<250:
    i,j=rng.integers(0,N,2)
    if i==j: continue
    a,b=(i,j) if pts[i,0]<pts[j,0] else (j,i)
    du=pts[b,0]-pts[a,0]; dv=pts[b,1]-pts[a,1]
    if du>0.7 and dv>0.7: pairs.append((a,b,du,dv))
ratios=[]; chainratios=[]; taus=[]; counts=[]; chains=[]
for a,b,du,dv in pairs:
    inside=np.where((pts[:,0]>=pts[a,0])&(pts[:,0]<=pts[b,0])&(pts[:,1]>=pts[a,1])&(pts[:,1]<=pts[b,1]))[0]
    cnt=max(len(inside)-2,1)  # interior points
    expected=lam_density*du*dv
    ratios.append(cnt/expected); counts.append(cnt)
    # longest chain between endpoints from prev values is not directly constrained above by b except prev[b] paths may pass outside rectangle? Any chain to b is within both coords, ok.
    ch=prev[b]  # includes points up to b, starting max possibly <=a? previous coordinates >=? Chain points <=b but could start u<a while still <=b and >=? They need not be >=a in a chain from a to b unless dp restricted. Recompute on inside incl endpoints.
    sub=pts[inside]; pp=np.empty(len(sub),dtype=int)
    # endpoints need be first/last by coordinates; sort inside by u then v
    srt=np.lexsort((sub[:,1],sub[:,0])); sub=sub[srt]
    for ii in range(len(sub)):
        m=(sub[:ii,0]<=sub[ii,0])&(sub[:ii,1]<=sub[ii,1])
        pp[ii]=(np.max(pp[:ii][m])+1) if np.any(m) else 1
    ch=int(pp[-1])
    chains.append(ch); chainratios.append(ch/np.sqrt(cnt+2)); taus.append(np.sqrt(du*dv))
ratios=np.array(ratios); chainratios=np.array(chainratios); taus=np.array(taus); counts=np.array(counts,float); chains=np.array(chains,float)
print(f'4 causal interval count/expectation mean={ratios.mean():.3f} std={ratios.std():.3f}')
print(f'4 longest-chain/sqrt(N_interval) mean={chainratios.mean():.3f} std={chainratios.std():.3f}')
print(f'4 corr(tau,sqrt(count))={np.corrcoef(taus,np.sqrt(counts))[0,1]:.4f} corr(tau,longest_chain)={np.corrcoef(taus,chains)[0,1]:.4f}')
