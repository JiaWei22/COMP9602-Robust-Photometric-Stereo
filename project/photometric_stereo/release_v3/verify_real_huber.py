"""Identify prior uncertified pixels from observations, compare to independent BFGS."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from experiment import load_object
from solvers import solve
root=Path('/data/comp9602_ps_20261017'); old=root/'runs/real_v2'
reports=[]
for obj in ['pot1PNG','buddhaPNG','catPNG','gobletPNG','harvestPNG','readingPNG']:
 L,Y,gt,mask,hashes=load_object(root/'data/pmsData'/obj)
 Y=Y/np.maximum(np.median(abs(Y),axis=0),1e-6)
 name=obj+('_eta0.01' if obj=='pot1PNG' else '')
 g=np.load(old/f'{name}_huber.npz')['g']; r=Y-L@g; v=np.clip(r,-.01,.01)
 primal=np.where(abs(r)<=.01,.5*r*r,.01*abs(r)-.00005).sum(0)
 P=np.linalg.pinv(L); v=v-L@(P@v); v/=np.maximum(np.max(abs(v),axis=0)/.01,1)
 dual=(Y*v-.5*v*v).sum(0); gap=(primal-dual)/(1+abs(primal)+abs(dual))
 idx=np.where(gap>1e-4)[0]
 assert len(idx)>0
 selected=Y[:,idx]
 new,cert=solve(L,selected,'huber',eta=.01,device='cuda:0',tol=1e-8,max_iter=30000)
 assert cert['converged'],(obj,max(c['max_relative_gap'] for c in cert['chunks']))
 errs=[]; gradients=[]
 for k,y in enumerate(selected.T):
  def fun(x):
   r=y-L@x; return np.where(abs(r)<=.01,.5*r*r,.01*abs(r)-.00005).sum()
  def jac(x): return -L.T@np.clip(y-L@x,-.01,.01)
  ref=minimize(fun,P@y,jac=jac,method='BFGS',options={'gtol':1e-10,'maxiter':20000})
  grad=float(np.linalg.norm(jac(ref.x))); assert grad<2e-6,(obj,idx[k],grad)
  error=abs(fun(new[:,k])-ref.fun)/(1+abs(ref.fun)); assert error<2e-6,(obj,idx[k],error)
  errs.append(error);gradients.append(grad)
 reports.append({'object':obj,'prior_unconverged':len(idx),'indices':idx.tolist(),'max_reference_relative_objective_error':max(errs),'max_reference_gradient_norm':max(gradients),'certificate':cert})
 print(obj,len(idx),max(errs),'PASS',flush=True)
(root/'verification_v3_real_huber.json').write_text(json.dumps({'passed':True,'solver':'Independent SciPy BFGS, analytic Huber gradient, initialized at L2','tol':1e-8,'results':reports},indent=2))
