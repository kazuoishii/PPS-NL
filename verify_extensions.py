"""Numerical stress checks; proofs in the manuscript establish the results.
Requires numpy. The seed and number of cases are fixed.
"""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent

def primal(J,H,A,return_a=False):
    U,sv,Vh=np.linalg.svd(J,full_matrices=False)
    coeff=U.T@H
    a0=-np.linalg.pinv(J)@H
    if np.linalg.norm(a0)<=A:
        av=a0
    elif A==0:av=np.zeros(J.shape[1])
    else:
        def avec(lam):return -Vh.T@((sv*coeff)/(sv*sv+lam))
        lo,hi=0.,1.
        while np.linalg.norm(avec(hi))>A:hi*=2
        for _ in range(100):
            mid=(lo+hi)/2
            if np.linalg.norm(avec(mid))>A:lo=mid
            else:hi=mid
        av=avec(hi)
    if return_a:return av
    return np.linalg.norm(J@av+H)

def main():
    rng=np.random.default_rng(20261108);dual_gap=0.;cases=60
    for k in range(cases):
        m,d=3,4;J=rng.normal(size=(m,d));H=rng.normal(size=m);A=float(rng.uniform(.05,.35))
        # Overdetermined outputs and zero matrices are also included.
        if k%3==0:J=rng.normal(size=(5,3));H=rng.normal(size=5)
        if k%10==0:J*=0
        val=primal(J,H,A)
        if val>1e-6:
            astar=primal(J,H,A,return_a=True)
            residual=J@astar+H;u=residual/np.linalg.norm(residual)
            dual=u@H-A*np.linalg.norm(J.T@u)
            dual_gap=max(dual_gap,abs(val-dual));assert abs(val-dual)<2e-5
        else:assert val<1e-6 # u=0 is sufficient within this tolerance
        B=A+.2;theta=.37
        vb=primal(J,H,B);vm=primal(J,H,theta*A+(1-theta)*B)
        assert vb<=val+2e-6
        assert abs(val-vb)<=np.linalg.norm(J,2)*abs(B-A)+2e-6
        assert vm<=theta*val+(1-theta)*vb+2e-6
        Jh=J+.01*rng.normal(size=J.shape);Hh=H+.01*rng.normal(size=H.shape)
        vh=primal(Jh,Hh,A)
        assert abs(vh-val)<=A*np.linalg.norm(Jh-J,2)+np.linalg.norm(Hh-H)+2e-6
        T=np.diag(rng.uniform(.5,2,size=len(H)));vt=primal(T@J,T@H,A)
        assert min(np.diag(T))*val-2e-6<=vt<=max(np.diag(T))*val+2e-6
    # f(x,y)=y-x^2, v=(sqrt(1-eta^2),eta), A=K=1.
    # On the unit ball L1=sqrt(5), L2=2, L3=0.
    eta=.03;vx=np.sqrt(1-eta*eta);A=K=1.;r=.2
    V=1+A*r+K*r*r/2;B=A+K*r;C=6*V*B+np.sqrt(5)*K
    delta=2*vx*vx-A;checked=0
    for k in range(100):
        a=rng.normal(size=2);a*=rng.uniform(0,A)/np.linalg.norm(a)
        b=rng.normal(size=2);b*=rng.uniform(0,K)/np.linalg.norm(b)
        for t in np.r_[-np.geomspace(1e-4,r,50),np.geomspace(1e-4,r,50)]:
            p=t*np.array([vx,eta])+t*t*a/2+t**3*b/6
            assert np.linalg.norm(p)<1
            response=abs(p[1]-p[0]**2)
            bound=max(0,delta*t*t/2-eta*abs(t)-C*abs(t)**3/6)
            assert response+1e-13>=bound;checked+=1
    # A polynomial illustrates convergence to the exact second-order minimum.
    # f=y-x^2+x^3; gamma_*=(t,t^2/2), delta_1=1.
    ts=np.geomspace(1e-2,1e-7,50)
    ratios=2*np.abs(-.5*ts**2+ts**3)/ts**2
    assert abs(ratios[-1]-1)<3e-7
    out={'seed':20261108,'matrix_cases':cases,'max_primal_dual_gap':float(dual_gap),'approximate_kernel_path_scale_checks':checked,'sharpness_example_last_ratio':float(ratios[-1]),'all_assertions_passed':True,'interpretation':'Numerical implementation checks only, not proofs or uniform derivative estimates.'}
    (ROOT/'extension_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
