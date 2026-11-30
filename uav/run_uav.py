"""Measured-band PPS-NL experiment. Runs from bundled sampled inputs; no TIFF needed."""
from pathlib import Path
import csv,json,time,sys,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(sys.argv[sys.argv.index('--input-dir')+1]).resolve() if '--input-dir' in sys.argv else Path(__file__).resolve().parent/'date_20260716'
SEED=20261109;N_SAMPLES=1000;N_DIR=4;BETAS=[0.,.5,.9,1.,1.5]
def writecsv(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def geom(z,v):
 R=z[:,0];N=z[:,1];S=R+N;k=len(R)
 J=np.stack((-2*N/S**2,2*R/S**2),1)/k
 H=float(np.sum((4*N*v[:,0]**2+4*(N-R)*v[:,0]*v[:,1]-4*R*v[:,1]**2)/S**3)/k)
 return J,H
def deltaf(z,d):
 R=z[:,0];N=z[:,1];S=R+N
 return np.mean(2*(R*d[...,1]-N*d[...,0])/(S*(S+d[...,0]+d[...,1])),axis=-1)
def fiber_delta(z,v,t):
 R=z[:,0];N=z[:,1];S=R+N;c=(N-R)/S;ds=v[:,0]+v[:,1];dc=2*(R*v[:,1]-N*v[:,0])/S**2
 st=S+t[:,None]*ds;ct=c+t[:,None]*dc
 zz=np.stack((st*(1-ct)/2,st*(1+ct)/2),axis=-1)
 assert zz.min()>0
 return np.abs(np.mean((zz[...,1]-zz[...,0])/(zz[...,1]+zz[...,0]),axis=-1)-np.mean(c))
def bounds(z,A):
 rho=.1*float(z.min());smin=z.sum(1)-np.sqrt(2)*rho;k=len(z)
 L1=float(np.linalg.norm(2*np.sqrt(2)/smin)/k);L2=float(np.linalg.norm(8/smin**2)/k);L3=float(np.linalg.norm(24*np.sqrt(2)/smin**3)/k)
 r=.8*rho
 while r+A*r*r/2>rho:r*=.9
 C=L3*(1+A*r)**3+3*L2*(1+A*r)*A
 return rho,r,C,L1,L2,L3
inputs=np.load(P/'measured_inputs.npz');rng=np.random.default_rng(SEED)
case_rows=[];direction_rows=[];representatives={};qfit=[];control_max=0.;bound_viol=0;checked=0;fiber_max=0.;positive_domain_min=1.;times=np.geomspace(.001,1,24);start=time.time()
for b in [1,2,4,8]:
 states=inputs[f'z{b}'];locs=inputs[f'rc{b}'];local=[]
 for ix,z in enumerate(states):
  k=len(z);R=z[:,0];N=z[:,1];S=R+N;J=np.stack((-2*N/S**2,2*R/S**2),1)/k;jn=float(np.linalg.norm(J));f0=float(np.mean((N-R)/S))
  for di in range(N_DIR):
   e=np.zeros_like(z) if di==0 else rng.normal(size=z.shape)
   if di==0:e[0,0]=1
   v=e-J*np.sum(J*e)/jn**2;v/=np.linalg.norm(v)
   if b==1:v=z/np.linalg.norm(z)*(-1 if di%2 else 1) # exact radial kernel avoids cancellation in projection
   _,H=geom(z,v);h=abs(H);eta=abs(float(np.sum(J*v)));amin=h/jn
   entry={'block_side':b,'pixels':k,'sample':ix,'row':int(locs[ix,0]),'col':int(locs[ix,1]),'direction':di,'mean_ndvi':f0,'Jnorm':jn,'eta':eta,'H':H,'h':h,'Amin':amin}
   direction_rows.append(entry);local.append((entry,z.copy(),v.copy()))
   if b==1:
    ts=np.r_[-times,times]*.05*z.min();control_max=max(control_max,float(np.abs(deltaf(z,ts[:,None,None]*v)).max()));continue
   for beta in BETAS:
    A=beta*amin;delta=max(h-jn*A,0.);rho,r,C,L1,L2,L3=bounds(z,A)
    rs=min(r,1.5*delta/C) if delta>1e-13 else r
    ts=np.r_[-times,times]*rs
    acc=-np.sign(H)*min(beta,1.)*amin*J/jn
    d=ts[:,None,None]*v+.5*ts[:,None,None]**2*acc
    resp=np.abs(deltaf(z,d));lower=np.maximum(0,delta*ts**2/2-eta*np.abs(ts)-C*np.abs(ts)**3/6)
    positive_domain_min=min(positive_domain_min,float((z+d).min()))
    gap=resp-lower;viol=int(np.sum(gap < -1e-12));bound_viol+=viol;checked+=len(ts)
    fr=fiber_delta(z,v,ts);fiber_max=max(fiber_max,float(fr.max()))
    taumax=max(0.,delta*rs**2/4-eta*rs) if delta>1e-13 else 0.
    # Coefficient agreement using analytic polynomial coefficient, separately from full response.
    coeff=abs(float(np.sum(J*acc))+H);coeferr=abs(coeff-delta)
    row={**{a:entry[a] for a in ['block_side','pixels','sample','direction']},'beta':beta,'certificate_positive':bool(delta>1e-13),'A':A,'delta_A':delta,'rho':rho,'r':r,'rstar':rs,'C':C,'tau_max':taumax,'bound_checks':len(ts),'violations':viol,'min_bound_gap':float(gap.min()),'coefficient_error':coeferr,'max_fiber_response':float(fr.max()),'L1':L1,'L2':L2,'L3':L3}
    case_rows.append(row)
 # Representative uses the prescribed first direction, nearest median h for that size.
 candidates=[q for q in local if q[0]['direction']==0];med=np.median([q[0]['h'] for q in candidates]);rep=min(candidates,key=lambda q:abs(q[0]['h']-med));representatives[str(b)]={'entry':rep[0],'z':rep[1].tolist(),'v':rep[2].tolist()}
 print('completed',b,'elapsed',round(time.time()-start,1),flush=True)
writecsv(P/'directions.csv',direction_rows);writecsv(P/'certificate_cases.csv',case_rows)
agg=[]
for b in [1,2,4,8]:
 rr=[x for x in direction_rows if x['block_side']==b];h=np.array([x['h'] for x in rr]);am=np.array([x['Amin'] for x in rr])
 agg.append({'side':b,'pixels':b*b,'patches':len(inputs[f'z{b}']),'directions':len(rr),'h_median':float(np.median(h)),'h_q25':float(np.quantile(h,.25)),'h_q75':float(np.quantile(h,.75)),'Amin_median':float(np.median(am)),'nonzero_h_above_1e_12':int(np.sum(h>1e-12)),'max_eta':max(x['eta'] for x in rr)})
budget=[]
for b in [2,4,8]:
 for beta in BETAS:
  rr=[x for x in case_rows if x['block_side']==b and x['beta']==beta]
  budget.append({'side':b,'beta':beta,'cases':len(rr),'median_rstar':float(np.median([x['rstar'] for x in rr])),'median_tau_max':float(np.median([x['tau_max'] for x in rr])),'q25_tau_max':float(np.quantile([x['tau_max'] for x in rr],.25)),'q75_tau_max':float(np.quantile([x['tau_max'] for x in rr],.75)),'nonempty_at_tau_1e_6':sum(x['tau_max']>=1e-6 for x in rr),'nonempty_at_tau_1e_4':sum(x['tau_max']>=1e-4 for x in rr),'nonempty_at_tau_1e_2':sum(x['tau_max']>=1e-2 for x in rr)})
summary={'seed':SEED,'sample_counts':json.loads(str(inputs['counts_json'])),'common_scale':float(inputs['scale']),'sizes':agg,'budgets':budget,'directions_total':len(direction_rows),'certificate_cases':len(case_rows),'signed_scales_per_case':48,'numerical_bound_checks':checked,'bound_violations_at_1e_12_tolerance':bound_viol,'max_fiber_response':fiber_max,'single_pixel_max_straight_response':control_max,'max_coefficient_error':max(x['coefficient_error'] for x in case_rows),'min_perturbed_band_coordinate':positive_domain_min,'representatives':representatives,'software':{'python':sys.version.split()[0],'numpy':np.__version__,'matplotlib':matplotlib.__version__},'scope':'Measured input states; specified mathematical readout and band-space paths. No physical detection or latent crop-state recovery claim.'}
(P/'results.json').write_text(json.dumps(summary,indent=2));writecsv(P/'size_summary.csv',agg);writecsv(P/'budget_summary.csv',budget)
assert bound_viol==0
assert control_max<1e-12 and fiber_max<1e-12
# Figures: distribution across input states and explicit paths at one declared example.
plt.rcParams.update({'font.size':9})
fig,ax=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
vals=[np.array([x['h'] for x in direction_rows if x['block_side']==b]) for b in [2,4,8]]
ax[0].boxplot(vals,tick_labels=['4','16','64'],showfliers=False);ax[0].set(yscale='log',xlabel='Pixels in aggregate',ylabel='Directional response h',title='4,000 prescribed directions per size')
ax[1].boxplot([np.array([x['Amin'] for x in direction_rows if x['block_side']==b]) for b in [2,4,8]],tick_labels=['4','16','64'],showfliers=False);ax[1].set(yscale='log',xlabel='Pixels in aggregate',ylabel='Minimum compensation budget',title='Fixed common band-coordinate scale')
for b in [2,4,8]:
 rr=[x for x in budget if x['side']==b and x['beta']<1];ax[2].plot([x['beta'] for x in rr],[x['median_tau_max'] for x in rr],'o-',label=f'{b*b} pixels')
ax[2].set(yscale='log',xlabel='A / A_min',ylabel='Median sufficient threshold ceiling',title='No sensor-noise calibration');ax[2].legend()
for ext in ['pdf','png']:fig.savefig(P/f'UAV_Aggregates.{ext}',dpi=180)
plt.close(fig)
rep=representatives['2'];z=np.array(rep['z']);v=np.array(rep['v']);J,H=geom(z,v);jn=np.linalg.norm(J);h=abs(H);amin=h/jn
fig,ax=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
for beta in [0.,.5,.9,1.]:
 A=beta*amin;rho,r,C,*_=bounds(z,A);delta=max(h-A*jn,0);rs=min(r,1.5*delta/C) if delta>1e-13 else r
 # Same scale range for visual comparisons, independent of each certificate endpoint.
 ts=np.geomspace(1e-5,.01,150);acc=-np.sign(H)*min(beta,1)*amin*J/jn
 response=np.abs(deltaf(z,ts[:,None,None]*v+.5*ts[:,None,None]**2*acc));ax[0].loglog(ts,np.maximum(response,1e-18),label=f'A/A_min={beta:g}')
 if beta==.5:
  tc=np.geomspace(rs*.001,rs,100);acc=-np.sign(H)*beta*amin*J/jn
  resp=np.abs(deltaf(z,tc[:,None,None]*v+.5*tc[:,None,None]**2*acc));lo=np.maximum(0,delta*tc**2/2-C*tc**3/6)
  ax[1].loglog(tc,resp,label='Quadratic path');ax[1].loglog(tc,lo,'--',label='Uniform lower bound');ax[1].loglog(tc,np.maximum(fiber_delta(z,v,tc),1e-18),':',label='Exact fiber (roundoff)')
aa=np.linspace(0,1.5,200);ax[2].plot(aa,np.maximum(1-aa,0));ax[2].set(xlabel='A / A_min',ylabel='delta_A / h',title='Scalar regular readout: exact formula')
ax[0].set(xlabel='Dimensionless path scale',ylabel='Mean-NDVI response',title='Representative measured 2x2 patch');ax[0].legend(fontsize=7)
ax[1].set(xlabel='Certified scale',ylabel='Mean-NDVI response',title='Restricted paths and exact fibers');ax[1].legend(fontsize=7)
for ext in ['pdf','png']:fig.savefig(P/f'UAV_Paths.{ext}',dpi=180)
plt.close(fig)
print(json.dumps({a:summary[a] for a in ['directions_total','certificate_cases','numerical_bound_checks','bound_violations_at_1e_12_tolerance','max_fiber_response','single_pixel_max_straight_response','max_coefficient_error','sizes','budgets']},indent=2))
