import json
from pathlib import Path
import numpy as np
import cvxpy as cp
from solvers import solve, evaluate

def verify(out):
    rng=np.random.default_rng(9602)
    L=rng.normal(size=(24,3)); L/=np.linalg.norm(L,axis=1,keepdims=True)
    gt=rng.normal(size=(3,12)); clean=L@gt
    Y=clean+.01*rng.normal(size=clean.shape)
    Y[rng.random(Y.shape)<.2]+=2
    reports=[]
    for method in ['l2','l1','huber']:
        g=cp.Variable((3,12)); r=Y-L@g
        f={'l2':lambda:.5*cp.sum_squares(r),'l1':lambda:cp.norm1(r),'huber':lambda:.5*cp.sum(cp.huber(r,.1))}[method]()
        problem=cp.Problem(cp.Minimize(f))
        assert problem.is_dcp()
        problem.solve(solver='CLARABEL',tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10,max_iter=500)
        assert problem.status in ['optimal','optimal_inaccurate'], problem.status
        estimates={}
        for device in ['cpu','cuda:0']:
            estimate,cert=solve(L,Y,method,device=device,tol=1e-8,max_iter=30000,chunk=12)
            residual=Y-L@estimate
            value={'l2':lambda:.5*np.sum(residual**2),'l1':lambda:np.abs(residual).sum(),'huber':lambda:np.where(np.abs(residual)<=.1,.5*residual**2,.1*np.abs(residual)-.005).sum()}[method]()
            relative=abs(value-problem.value)/(1+abs(problem.value))
            assert relative<2e-6,(method,device,relative)
            assert cert['converged'],(method,cert)
            exact,_=solve(L,clean,method,device=device,tol=1e-9,max_iter=30000,chunk=12)
            assert np.max(np.abs(exact-gt))<1e-6
            estimates[device]=estimate
            reports.append({'method':method,'device':device,'reference_objective':problem.value,'objective':value,'relative_difference':relative,'certificate':cert})
        assert np.max(np.abs(estimates['cpu']-estimates['cuda:0']))<1e-6
    Path(out).write_text(json.dumps({'passed':True,'checks':'DCP, reference objectives, dual gaps, noiseless recovery, CPU/GPU parity','results':reports},indent=2))
    print('VERIFICATION PASSED',flush=True)
if __name__=='__main__':
    import sys
    verify(sys.argv[1])
