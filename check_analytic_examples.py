from pathlib import Path
import json
import numpy as np
from verify_extensions import primal
J=np.array([[0.,1.,0.],[0.,0.,0.]])
H=np.array([-2.,2.]); gap=0.; err=0.
for A in np.linspace(0,4,401):
    b=min(A,2.);delta=np.hypot(2-b,2.);a=np.array([0,b,0]);u=(J@a+H)/delta
    gap=max(gap,abs(delta-(u@H-A*np.linalg.norm(J.T@u))))
    assert abs(primal(J,H,A)-delta)<1e-12
    for t in [-.4,-.01,.01,.4]:
        f=np.array([(b/2-1)*t*t,t*t])
        err=max(err,abs(np.linalg.norm(f)-delta*t*t/2))
for M in [1,10,100,1000]:
    t=1/M
    assert abs(t*t-M*t**3)<1e-15
assert gap<1e-12 and err<1e-12
out={'budgets':401,'dual_gap':gap,'exact_response_error':err,'cubic_cancellation_M':[1,10,100,1000],'all_assertions_passed':True}
Path(__file__).with_name('analytic_example_checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
