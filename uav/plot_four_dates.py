from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
D=['20260716','20260813','20260925','20261012'];labels=['16 Jul','13 Aug','25 Sep','12 Oct'];colors=['#2166ac','#b2182b','#4d9221','#762a83']
def aggregate():
 results={d:json.loads((P/('date_'+d)/'results.json').read_text()) for d in D};rows=[]
 for d,r in results.items():
  for s in r['sizes']:
   rows.append({'date':d,**s})
 with open(P/'four_date_size_summary.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 budgets=[{'date':d,**x} for d,r in results.items() for x in r['budgets']]
 with open(P/'four_date_budget_summary.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(budgets[0]));w.writeheader();w.writerows(budgets)
 summary={'dates':D,'common_scale':results[D[0]]['common_scale'],'total_tiles':16000,'direction_evaluations':sum(r['directions_total'] for r in results.values()),'multi_pixel_directions':48000,'certificate_cases':sum(r['certificate_cases'] for r in results.values()),'numerical_bound_checks':sum(r['numerical_bound_checks'] for r in results.values()),'positive_bound_checks':4*1728000,'trivial_bound_checks':4*1152000,'violations':sum(r['bound_violations_at_1e_12_tolerance'] for r in results.values()),'max_fiber_response':max(r['max_fiber_response'] for r in results.values()),'max_single_pixel_response':max(r['single_pixel_max_straight_response'] for r in results.values()),'max_coefficient_error':max(r['max_coefficient_error'] for r in results.values()),'max_eta':max(x['max_eta'] for r in results.values() for x in r['sizes']),'all_multi_pixel_h_nonzero':all(x['nonzero_h_above_1e_12']==4000 for r in results.values() for x in r['sizes'] if x['pixels']>1),'nonempty_at_tau_1e_2':sum(x['nonempty_at_tau_1e_2'] for x in budgets),'size_rows':rows,'budget_rows':budgets,'representative_date':'20260716','date_source':'Explicit user-provided mapping','scope':'Four snapshots of one flower garden, not independent sites; no paired-pixel trajectories or radiometric change attribution.'}
 (P/'four_date_results.json').write_text(json.dumps(summary,indent=2))
 plt.rcParams.update({'font.size':9})
 fig,ax=plt.subplots(1,3,figsize=(10,3.3),layout='constrained')
 for d,l,c in zip(D,labels,colors):
  ss=[x for x in rows if x['date']==d and x['pixels']>1]
  ax[0].plot([x['pixels'] for x in ss],[x['h_median'] for x in ss],'o-',label=l,color=c)
  ax[1].plot([x['pixels'] for x in ss],[x['Amin_median'] for x in ss],'o-',label=l,color=c)
  bs=[x for x in budgets if x['date']==d and x['side']==2 and x['beta']<1]
  ax[2].plot([x['beta'] for x in bs],[x['median_tau_max'] for x in bs],'o-',label=l,color=c)
 for a in ax[:2]:a.set_xscale('log',base=4);a.set_xticks([4,16,64],['4','16','64']);a.set_xlabel('Pixels in aggregate');a.set_yscale('log')
 ax[0].set(title='Second-order response',ylabel='Median h');ax[0].legend(fontsize=7)
 ax[1].set(title='Compensation budget',ylabel='Median A_min')
 ax[2].set(yscale='log',xlabel='A / A_min',ylabel='Median threshold ceiling',title='Four-pixel certificates')
 for ext in ['pdf','png']:fig.savefig(P/f'UAV_FourDate_Aggregates.{ext}',dpi=180)
 plt.close(fig)
 print(json.dumps({k:v for k,v in summary.items() if k not in ['size_rows','budget_rows']},indent=2))
if __name__=='__main__':aggregate()
