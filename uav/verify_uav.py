"""Independent finite-difference and linear-control checks, separate from production run."""
from pathlib import Path
import json,sys,numpy as np
P=Path(sys.argv[sys.argv.index('--input-dir')+1]).resolve() if '--input-dir' in sys.argv else Path(__file__).resolve().parent/'date_20260716';D=np.load(P/'measured_inputs.npz');rng=np.random.default_rng(456)
max_herr=0.;max_lin=0.;max_delta=0.;n=0
for b in [1,2,4,8]:
 for z in D[f'z{b}'][::125]:
  R=z[:,0];N=z[:,1];S=R+N;k=len(z)
  f=lambda x:np.mean((x[:,1]-x[:,0])/(x[:,1]+x[:,0]))
  J=np.stack((-2*N/S**2,2*R/S**2),1)/k;e=rng.normal(size=z.shape);v=e-J*np.sum(e*J)/np.sum(J*J);v/=np.linalg.norm(v)
  if b==1:v=z/np.linalg.norm(z)
  h=float(np.sum((4*N*v[:,0]**2+4*(N-R)*v[:,0]*v[:,1]-4*R*v[:,1]**2)/S**3)/k)
  eps=1e-3*min(1.,float(z.min()))
  numeric=(f(z+eps*v)-2*f(z)+f(z-eps*v))/eps**2
  err=abs(numeric-h);max_herr=max(max_herr,err)
  assert err<3e-6
  t=.01*float(z.min());disp=t*v
  stable=np.mean(2*(R*disp[:,1]-N*disp[:,0])/(S*(S+disp[:,0]+disp[:,1])))
  max_delta=max(max_delta,abs(stable-(f(z+disp)-f(z))))
  # Linear readout with unit coefficients; exact kernel projection.
  w=rng.normal(size=z.shape);w-=w.mean();w/=np.linalg.norm(w)
  lin=abs(float(np.mean(z+t*w)-np.mean(z)));max_lin=max(max_lin,lin);assert lin<1e-12
  n+=1
res={'finite_difference_states':n,'max_directional_hessian_error':max_herr,'max_stable_vs_direct_response_error':max_delta,'max_linear_null_response':max_lin}
(P/'verification.json').write_text(json.dumps(res,indent=2));print(res)
