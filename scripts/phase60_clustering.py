import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
exec(open(Path(__file__).with_name('phase19_links.py')).read().split("T=6.0; rho=70.0")[0])

T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9500); H=heights_nd(P)
t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
coords=P/ell  # ell units, periodic not needed (diamond)
tree=cKDTree(coords)
nl=int(H.max())+1; kmid=nl//2
for name,sel in [
    ('layer kmid',H==kmid),
    ('layer kmid-1',H==kmid-1),
    ('tau shell 8.5-9.5', (tau/ell>=8.5)&(tau/ell<9.5)),
    ('all points tau 7-11', (tau/ell>=7.0)&(tau/ell<11.0)),
]:
    idxs=np.where(sel)[0]
    neigh=tree.query_ball_point(coords[idxs],r=2.0)
    cnt=np.array([len(x)-1 for x in neigh])
    print(f'{name}: n={len(idxs)} mean neighbors within 2ell = {cnt.mean():.3f} median={np.median(cnt):.1f}')
print('Poisson expectation within r=2ell (4D ball vol=2.618):',2.618)
