"""Independent LP (HiGHS) and differentiable Huber (BFGS) references."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize
from solvers import solve
rng=np.random.default_rng(9602)
L=rng.normal(size=(24,3)); L/=np.linalg.norm(L,axis=1,keepdims=True)
gt=rng.normal(size=(3,12)); clean=L@gt
Y=clean+.01*rng.normal(size=clean.shape); Y[rng.random(Y.shape)<.2]+=2
reports=[]
for method in ['l2','l1','huber']:
    reference=0.
    for y in Y.T:
        if method=='l2':
            x=np.linalg.lstsq(L,y,rcond=None)[0]; reference+=.5*np.sum((y-L@x)**2)
        elif method=='l1':
            A=np.vstack([np.hstack([L,-np.eye(24)]),np.hstack([-L,-np.eye(24)])])
            fit=linprog(np.r_[np.zeros(3),np.ones(24)],A_ub=A,b_ub=np.r_[y,-y],bounds=[(None,None)]*3+[(0,None)]*24,method='highs')
            assert fit.success; reference+=fit.fun
        else:
            def fun(x):
                r=y-L@x; return np.where(abs(r)<=.1,.5*r*r,.1*abs(r)-.005).sum()
            def jac(x): return -L.T@np.clip(y-L@x,-.1,.1)
            fit=minimize(fun,np.linalg.lstsq(L,y,rcond=None)[0],jac=jac,method='BFGS',options={'gtol':1e-10,'maxiter':5000})
            assert np.linalg.norm(jac(fit.x))<1e-6; reference+=fit.fun
    estimates={}
    for device in ['cpu','cuda:0']:
        g,cert=solve(L,Y,method,device=device,tol=1e-8,max_iter=30000,chunk=12)
        r=Y-L@g
        value={'l2':lambda:.5*np.sum(r*r),'l1':lambda:abs(r).sum(),'huber':lambda:np.where(abs(r)<=.1,.5*r*r,.1*abs(r)-.005).sum()}[method]()
        relative=abs(value-reference)/(1+abs(reference))
        assert relative<2e-6,(method,device,relative)
        assert cert['converged'],(method,cert)
        exact,_=solve(L,clean,method,device=device,tol=1e-9,max_iter=30000,chunk=12)
        assert np.max(abs(exact-gt))<1e-6
        estimates[device]=g
        reports.append({'method':method,'device':device,'reference_objective':reference,'objective':value,'relative_difference':relative,'certificate':cert})
    assert np.max(abs(estimates['cpu']-estimates['cuda:0']))<1e-6
Path(sys.argv[1]).write_text(json.dumps({'passed':True,'references':'NumPy least squares; SciPy HiGHS LP; SciPy BFGS with analytic Huber gradient','checks':'objective, dual certificate, noiseless recovery, CPU/GPU agreement','results':reports},indent=2))
print('VERIFICATION PASSED',flush=True)
