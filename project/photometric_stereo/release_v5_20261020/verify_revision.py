"""Independent numerical checks, run before launching new expensive experiments."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linprog
from solvers import solve
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
assert not Path(a.out).exists()
rng=np.random.default_rng(9602); L=rng.normal(size=(24,3));L/=np.linalg.norm(L,axis=1,keepdims=True); true=rng.normal(size=(3,12));clean=L@true; Y=clean+.01*rng.normal(size=clean.shape);Y[rng.random(Y.shape)<.2]+=2
reports=[]
for method in ['l2','l1','huber']:
 for eta in ([.001,.003,.01,.1,1.] if method=='huber' else [.1]):
  refs=[]
  for y in Y.T:
   if method=='l2': refs.append(.5*np.sum((y-L@np.linalg.lstsq(L,y,rcond=None)[0])**2)); continue
   if method=='l1':
    A=np.vstack([np.hstack([L,-np.eye(24)]),np.hstack([-L,-np.eye(24)])]);fit=linprog(np.r_[np.zeros(3),np.ones(24)],A_ub=A,b_ub=np.r_[y,-y],bounds=[(None,None)]*3+[(0,None)]*24,method='highs');assert fit.success;refs.append(fit.fun);continue
   def fun(x):
    r=y-L@x;return np.where(abs(r)<=eta,.5*r*r,eta*abs(r)-.5*eta*eta).sum()/eta
   def jac(x): return -L.T@np.clip(y-L@x,-eta,eta)/eta
   fit=minimize(fun,np.linalg.lstsq(L,y,rcond=None)[0],jac=jac,method='BFGS',options={'gtol':1e-10,'maxiter':10000}); assert np.linalg.norm(jac(fit.x))<1e-5;refs.append(fun(fit.x))
  for matched in [False,True]:
   g,c=solve(L,Y,method,eta,device=a.device,tol=1e-9,max_iter=30000,chunk=12,matched_scale=matched);assert c['converged'],(method,eta,matched)
   r=Y-L@g
   vals=.5*(r*r).sum(0) if method=='l2' else abs(r).sum(0) if method=='l1' else np.where(abs(r)<=eta,.5*r*r,eta*abs(r)-.5*eta*eta).sum(0)/eta
   error=float(np.max(abs(vals-refs)/(1+abs(np.array(refs)))));assert error<1e-6,(method,eta,matched,error)
   reports.append({'method':method,'eta':eta,'matched_scale':matched,'max_relative_reference_difference':error,'certificate':c})
# Independently verify scale identity of dual and gap for arbitrary feasible q.
q=rng.normal(size=Y.shape);q-=L@np.linalg.pinv(L)@q;q/=np.maximum(abs(q).max(0),1.)
scale_checks=[]
for eta in [.001,.01,1.]:
 u=eta*q; residual=Y-L@np.linalg.lstsq(L,Y,rcond=None)[0]; P=np.where(abs(residual)<=eta,.5*residual**2,eta*abs(residual)-.5*eta**2).sum(0);D=(Y*u).sum(0)-.5*(u*u).sum(0)
 Dscaled=(Y*q).sum(0)-eta*.5*(q*q).sum(0); assert np.allclose(D/eta,Dscaled)
 a1=(P-D)/(eta+abs(P)+abs(D));a2=(P/eta-Dscaled)/(1+abs(P/eta)+abs(Dscaled));assert np.allclose(a1,a2); assert np.max(abs(L.T@q))<1e-12
 scale_checks.append({'eta':eta,'max_identity_difference':float(abs(a1-a2).max())})
Path(a.out).write_text(json.dumps({'passed':True,'device':a.device,'reference':'numpy least squares, scipy HiGHS LP, analytic-gradient BFGS','results':reports,'scale_checks':scale_checks},indent=2));print('VERIFICATION PASSED')
