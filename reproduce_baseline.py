"""Reproduce PPS-NL E1--E4 and Figure 2. Run from any working directory."""
from pathlib import Path
import csv, json, platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def save_csv(name, header, rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)

def main():
    pos=np.geomspace(1e-6,.5,160)
    t=np.concatenate((-pos[::-1],pos));response=np.abs(t*t+t**3)
    lo=t*t/2;hi=3*t*t/2
    assert np.all(response>=lo-1e-15) and np.all(response<=hi+1e-15)
    slope=float(np.polyfit(np.log(pos[:60]),np.log(pos[:60]**2+pos[:60]**3),1)[0])
    save_csv('E1.csv',['t','response','lower','upper'],zip(t,response,lo,hi))
    # The manuscript specifies 160 scales for each of the two E2 paths.
    t2=pos.copy();straight=t2*t2;curved=np.abs(t2*t2-t2*t2)
    assert np.all(curved==0)
    save_csv('E2.csv',['path','t','response'],[(kind,float(ti),float(yi)) for kind,ys in [('straight',straight),('fiber',curved)] for ti,yi in zip(t2,ys)])
    t3=np.linspace(0,2,401);relu=np.maximum(t3-1,0)
    assert np.all(relu[t3<=1]==0)
    save_csv('E3.csv',['t','response'],zip(t3,relu))
    budgets=np.linspace(0,4,401);delta=np.maximum(2-budgets,0);scale=.1
    ay=np.minimum(budgets,2);e4=np.abs(ay*scale**2/2-scale**2)
    assert np.allclose(e4,delta*scale**2/2,atol=1e-15,rtol=1e-13)
    save_csv('E4.csv',['A','minimizing_ay','delta_A','t','response'],zip(budgets,ay,delta,np.full(401,scale),e4))
    r=.69;V=1+r+r*r/2;B=1+r;C=6*V*B+np.sqrt(5)
    rstar=min(r,3/(2*C));contain=r+r*r/2+r**3/6
    assert contain<1 and np.isclose(rstar,.06884999,atol=1e-8)
    fig,ax=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    ax[0,0].loglog(pos,pos**2+pos**3,label='response');ax[0,0].loglog(pos,pos**2/2,'--',label='lower');ax[0,0].loglog(pos,1.5*pos**2,':',label='upper')
    ax[0,0].set(title='E1: smooth response',xlabel='scale',ylabel='output response');ax[0,0].legend()
    tt=np.linspace(-.5,.5,201);ax[0,1].plot(tt,np.zeros_like(tt),label='straight path');ax[0,1].plot(tt,tt**2,label='fiber path');ax[0,1].set(title='E2: paths in state space',xlabel='x',ylabel='y');ax[0,1].legend()
    ax[1,0].plot(t3,relu);ax[1,0].axvline(1,ls='--',color='gray');ax[1,0].set(title='E3: activation boundary',xlabel='scale',ylabel='output response')
    ax[1,1].plot(budgets,delta);ax[1,1].set(title='E4: constrained residual',xlabel='acceleration budget A',ylabel='delta_A')
    for ext in ['png','pdf']:fig.savefig(ROOT/f'Figure2_Baseline.{ext}',dpi=200)
    plt.close(fig)
    out={'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__,'E1_records':320,'E2_records':320,'E3_records':401,'E4_records':401,'E1_small_scale_slope':slope,'E1_detection_lower':float(np.sqrt(4e-4/2)),'uniform_example':{'r':r,'containment':contain,'V':V,'B':B,'C':float(C),'r_star':float(rstar)},'all_assertions_passed':True}
    (ROOT/'baseline_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
