"""Synthetic PPS-NL example. All maps are simulated; no UAV observations are modeled."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sympy as sp
BASE=Path(__file__).resolve().parent

def geometry(L,c,A):
 a=np.exp(-L); b=1-a; u=c*b; den=.4+.15*u
 j1=.18/den**2*c*a; j2=.18/den**2*b
 s=np.hypot(c*a,b); normj=np.hypot(j1,j2)
 v1=b/s;v2=-c*a/s
 H=.18/den**2*((-c*a)*v1*v1+2*a*v1*v2)
 h=np.abs(H);delta=np.maximum(h-A*normj,0)
 return h,delta,j1,j2,v1,v2,H

def reflectance(L,c):
 u=c*(1-np.exp(-L));return .2+.3*u,.2-.15*u

def f(L,c):
 N,R=reflectance(L,c);return (N-R)/(N+R)

L0,c0=1.,.6
h0,_,j1,j2,v1,v2,H0=geometry(L0,c0,0)
sj=np.hypot(j1,j2); amin=h0/sj; A=amin/2
_,delta,*_=geometry(L0,c0,A)
rho=.1; r=.09; K=1.
# Uniform bounds on the coordinate box containing the entire closed rho-ball.
am=np.exp(-(L0-rho));bm=1-np.exp(-(L0+rho));cm=c0+rho
umin=(c0-rho)*(1-np.exp(-(L0-rho)));denmin=.4+.15*umin
U1=np.hypot(cm*am,bm)
# Frobenius norms bound the relevant multilinear operator norms.
U2=am*np.sqrt(cm**2+2);U3=am*np.sqrt(cm**2+3)
F1=.18/denmin**2;F2=.054/denmin**3;F3=.0243/denmin**4
L1=F1*U1;L2=F2*U1**2+F1*U2
L3=F3*U1**3+3*F2*U1*U2+F1*U3
V=1+A*r+K*r*r/2;B=A+K*r;C=L3*V**3+3*L2*V*B+L1*K
rstar=min(r,1.5*delta/C);tau=1e-5;detstart=2*np.sqrt(tau/delta)
assert r+A*r*r/2+K*r**3/6<=rho
assert detstart<rstar
tau_max=delta*rstar**2/4
noise_scenario_tau=.01
noise_scenario_start=2*np.sqrt(noise_scenario_tau/delta)
assert noise_scenario_start>rstar
# Independent symbolic differentiation of the explicitly defined readout.
l,cc=sp.symbols('l cc',real=True)
u=cc*(1-sp.exp(-l));ff=sp.Rational(45,100)*u/(sp.Rational(4,10)+sp.Rational(15,100)*u)
grad=sp.lambdify((l,cc),sp.Matrix([sp.diff(ff,l),sp.diff(ff,cc)]),'numpy')
hess=sp.lambdify((l,cc),sp.hessian(ff,(l,cc)),'numpy')
vv=np.array([v1,v2]);gg=np.asarray(grad(L0,c0)).ravel();HH=np.asarray(hess(L0,c0))
assert abs(gg@vv)<1e-13
assert np.allclose(vv@HH@vv,H0,rtol=1e-12)
# Three explicit paths with the same initial velocity.
t=np.geomspace(1e-4,.2,241)
z0=np.array([L0,c0]);g=gg;acc=-np.sign(H0)*A*g/np.linalg.norm(g)
straight=z0+t[:,None]*vv
quadratic=straight+.5*t[:,None]**2*acc
u0=c0*(1-np.exp(-L0));fiberL=L0+t*v1;fiberc=u0/(1-np.exp(-fiberL))
rs=np.abs(f(straight[:,0],straight[:,1])-f(L0,c0))
rq=np.abs(f(quadratic[:,0],quadratic[:,1])-f(L0,c0))
rf=np.abs(f(fiberL,fiberc)-f(L0,c0))
assert np.max(rf)<1e-14
assert np.all(rq[t<=rstar] >= delta*t[t<=rstar]**2/4-1e-14)
# Numerical stress check is separate from the analytical uniform proof.
rng=np.random.default_rng(20261107);test_t=np.r_[-np.linspace(.001,rstar,81)[::-1],np.linspace(.001,rstar,81)]
minmargin=np.inf
for _ in range(512):
 ang=rng.uniform(0,2*np.pi);aa=A*rng.random()**.5*np.array([np.cos(ang),np.sin(ang)])
 ang=rng.uniform(0,2*np.pi);bb=K*rng.random()**.5*np.array([np.cos(ang),np.sin(ang)])
 zz=z0+test_t[:,None]*vv+.5*test_t[:,None]**2*aa+test_t[:,None]**3*bb/6
 residual=np.abs(f(zz[:,0],zz[:,1])-f(L0,c0))-delta*test_t**2/4
 minmargin=min(minmargin,float(np.min(residual)))
 assert np.min(residual)>-1e-13
# Spatial pattern is a synthetic field, explicitly known to the simulator.
xy=np.linspace(0,1,128);X,Y=np.meshgrid(xy,xy)
Lmap=.5+2.5*(.5+.5*np.sin(2*np.pi*X)*np.cos(2*np.pi*Y))
cmap=.25+.65*(.5+.5*np.cos(4*np.pi*X+.4)*np.sin(2*np.pi*Y+.3))
N,R=reflectance(Lmap,cmap)
hmap,dmap,*_=geometry(Lmap,cmap,A);ndvi=f(Lmap,cmap)
_,_,mj1,mj2,*_=geometry(Lmap,cmap,A)
aminmap=hmap/np.hypot(mj1,mj2)
np.savez_compressed(BASE/'synthetic_maps.npz',x=xy,y=xy,L=Lmap,cover=cmap,NIR=N,red=R,NDVI=ndvi,h=hmap,A_min=aminmap,delta_A=dmap)
with open(BASE/'path_responses.csv','w') as fh:
 w=csv.writer(fh);w.writerow(['scale','straight','bounded_quadratic','exact_fiber','uniform_lower_bound','inside_certificate','straight_cover_deviation','quadratic_cover_deviation'])
 w.writerows(zip(t,rs,rq,rf,delta*t*t/4,t<=rstar,straight[:,1]-fiberc,quadratic[:,1]-fiberc))
result={k:float(v) for k,v in dict(L0=L0,c0=c0,NDVI0=f(L0,c0),h=h0,Jnorm=sj,minimum_compensation_acceleration=amin,A=A,delta_A=delta,rho=rho,r=r,K=K,U1=U1,U2=U2,U3=U3,L1=L1,L2=L2,L3=L3,V=V,B=B,C=C,r_star=rstar,tau=tau,detection_start=detstart,tau_max=tau_max,scenario_tau=noise_scenario_tau,scenario_detection_start=noise_scenario_start,working_radius_threshold_ceiling=delta*r*r/4,exact_fiber_max_response=np.max(rf),sampled_cubic_min_margin=minmargin).items()}
result['initial_velocity']=[float(v1),float(v2)];result['quadratic_acceleration']=acc.tolist();result['sampled_cubic_paths']=512;result['map_shape']=[128,128]
(BASE/'results.json').write_text(json.dumps(result,indent=2))
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':9,'legend.fontsize':8,'font.family':'DejaVu Sans'})
fig,axs=plt.subplots(3,2,figsize=(8.4,9.3),layout='constrained')
fig.suptitle('Vegetation-index-inspired synthetic observation example',fontsize=12)
for ax,dat,title,cmapp,label in [(axs[0,0],Lmap,'(a) Latent density coordinate L','viridis','L (dimensionless)'),(axs[0,1],cmap,'(b) Latent cover fraction c','YlGn','cover fraction'),(axs[1,0],ndvi,'(c) Model NDVI','YlGn','NDVI'),(axs[1,1],aminmap,r'(d) Minimum compensation acceleration $A_{min}$','magma',r'$A_{min}$ (fixed coordinate metric)')]:
 im=ax.imshow(dat,origin='lower',extent=[0,1,0,1],cmap=cmapp);ax.set_title(title);fig.colorbar(im,ax=ax,pad=.02,shrink=.85,label=label)
for ax in axs[:2].ravel():ax.set_xlabel('normalized field x');ax.set_ylabel('normalized field y')
ax=axs[2,0]
ax.plot(t,straight[:,1]-fiberc,label='Straight minus fiber')
ax.plot(t,quadratic[:,1]-fiberc,label='Bounded quadratic minus fiber')
ax.axhline(0,color='green',ls='--',label='Exact fiber reference')
ax.axvline(rstar,color='gray',ls='--',lw=1)
ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0));ax.set_xlabel('scale t (positive branch)');ax.set_ylabel('cover deviation c(t) - c_fiber(t)');ax.set_title('(e) Deviation from the exact fiber');ax.legend();ax.grid(alpha=.25)
ax=axs[2,1];ax.loglog(t,rs,label='Straight');ax.loglog(t,rq,label='Bounded quadratic');ax.loglog(t,np.maximum(rf,1e-17),'--',label='Exact fiber (roundoff)');ax.loglog(t[t<=rstar],delta*t[t<=rstar]**2/4,'k:',label=r'Certified $\delta_A t^2/4$')
ax.axvline(rstar,color='gray',ls='--',lw=1);ax.set_title('(f) Finite response and certified bound');ax.set_xlabel('scale |t|');ax.set_ylabel('absolute NDVI change');ax.legend(loc='lower right');ax.grid(alpha=.25)
fig.supxlabel('All panels are synthetic. Maps are model diagnostics, not measured detection probabilities.',fontsize=9)
fig.savefig(BASE/'PPS_NL_Vegetation_Synthetic.png',dpi=240)
fig.savefig(BASE/'PPS_NL_Vegetation_Synthetic.pdf')
# Supplementary diagnostic retains the budget-dependent residual map.
fig2,ax2=plt.subplots(figsize=(4.8,4),layout='constrained')
im=ax2.imshow(dmap,origin='lower',extent=[0,1,0,1],cmap='magma')
fig2.colorbar(im,ax=ax2,label=r'$\delta_A$ (model units)')
ax2.set(xlabel='normalized field x',ylabel='normalized field y',title=f'Supplementary diagnostic at fixed A = {A:.4f}')
fig2.savefig(BASE/'Supplementary_delta_A.png',dpi=200)
with open(BASE/'threshold_sensitivity.csv','w') as fh:
 w=csv.writer(fh);w.writerow(['tau','lower_scale','upper_scale','nonempty_closed_interval'])
 for tt in [1e-5,1e-4,tau_max,1e-3,1e-2]:
  lo=2*np.sqrt(tt/delta);w.writerow([tt,lo,rstar,bool(lo<=rstar*(1+1e-14))])
print(json.dumps(result,indent=2))
