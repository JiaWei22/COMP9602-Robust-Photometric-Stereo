"""Read-only audit of released solvers. Run on existing Huawei CPU runtime.
Outputs JSON to stdout; does not edit releases or experiment artifacts.
"""
import importlib.util, json, hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linprog, minimize
torch.set_num_threads(1)
root=Path('/data/comp9602_ps_20261017')
rng=np.random.default_rng(960217)
reports=[]
def hub(r,eta):
    return np.where(abs(r)<=eta,.5*r*r,eta*abs(r)-.5*eta*eta)
for version in ['release_v3','release_v4']:
    path=root/version/'solvers.py'
    spec=importlib.util.spec_from_file_location(version,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for m in [12,24]:
        L=rng.normal(size=(m,3));L/=np.linalg.norm(L,axis=1)[:,None]
        Y=L@rng.normal(size=(3,5))+.02*rng.normal(size=(m,5))
        Y[rng.random(Y.shape)<.2]+=2
        eta=.1; Q,R=np.linalg.qr(L,mode='reduced'); P=np.linalg.pinv(L)
        x=rng.normal(size=(3,)); y=Y[:,0]
        grad=-Q.T@np.clip(y-Q@x,-eta,eta)
        eps=1e-6
        fd=np.array([(hub(y-Q@(x+eps*np.eye(3)[k]),eta).sum()-hub(y-Q@(x-eps*np.eye(3)[k]),eta).sum())/(2*eps) for k in range(3)])
        assert np.max(abs(grad-fd))<1e-8
        r=y-L@rng.normal(size=3); e=np.sign(r)*np.maximum(abs(r)-eta,0)
        assert np.allclose(hub(r,eta),.5*(r-e)**2+eta*abs(e),atol=1e-14)
        s=2.7
        assert np.allclose(hub(r/s,eta),hub(r,eta*s)/(s*s),atol=1e-14)
        for method in ['l2','l1','huber']:
            g,cert=module.solve(L,Y,method,eta=eta,tol=1e-8,max_iter=30000,chunk=3)
            assert cert['converged'],(version,m,method)
            errors=[]; feq=[]; fbox=[]; gaps=[]; stat=[]
            for j,y in enumerate(Y.T):
                r=y-L@g[:,j]
                if method=='l1':
                    A=np.vstack([np.c_[L,-np.eye(m)],np.c_[-L,-np.eye(m)]])
                    fit=linprog(np.r_[np.zeros(3),np.ones(m)],A_ub=A,b_ub=np.r_[y,-y],bounds=[(None,None)]*3+[(0,None)]*m,method='highs')
                    assert fit.success
                    u=fit.ineqlin.marginals[:m]-fit.ineqlin.marginals[m:]
                    assert np.max(abs(L.T@u))<1e-8
                    assert abs(y@u-fit.fun)<1e-8
                    primal=abs(r).sum(); ref=fit.fun; bound=1
                    stat.append(float(np.max(abs(L.T@u))))
                elif method=='huber':
                    def fun(a):return hub(y-L@a,eta).sum()
                    def jac(a):return -L.T@np.clip(y-L@a,-eta,eta)
                    fit=minimize(fun,P@y,jac=jac,method='BFGS',options={'gtol':1e-11,'maxiter':5000})
                    assert np.linalg.norm(jac(fit.x))<1e-6
                    primal=fun(g[:,j]);ref=fit.fun;u=np.clip(r,-eta,eta);bound=eta
                    stat.append(float(np.max(abs(jac(g[:,j])))))
                else:
                    ref=.5*np.sum((y-L@np.linalg.lstsq(L,y,rcond=None)[0])**2)
                    primal=.5*(r@r);u=r;bound=None
                    stat.append(float(np.max(abs(L.T@r))))
                u=u-L@(P@u)
                if bound is not None:u=u/max(1,np.max(abs(u))/bound)
                dual=y@u-(.5*u@u if method!='l1' else 0)
                gap=(primal-dual)/(1+abs(primal)+abs(dual))
                assert gap>=-1e-10
                assert abs(primal-ref)/(1+abs(ref))<2e-7
                errors.append(abs(primal-ref)/(1+abs(ref)))
                feq.append(float(np.max(abs(L.T@u))))
                fbox.append(0 if bound is None else float(max(0,np.max(abs(u))-bound)))
                gaps.append(float(gap))
            reports.append(dict(version=version,lights=m,method=method,pixels=5,max_objective_difference=max(errors),max_dual_equality_residual=max(feq),max_box_violation=max(fbox),max_recomputed_gap=max(gaps),max_stationarity_or_reference_KKT=max(stat),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if version=='release_v4':
            g,c=module.solve(L,Y,'l1',max_iter=1,tol=1e-8,chunk=3)
            assert c['converged'] and sum(t['lp_polished_pixels'] for t in c['chunks'])>0
    bad=np.c_[L[:,0],L[:,0],L[:,2]]
    try:module.solve(bad,Y,'huber')
    except ValueError:pass
    else:raise AssertionError('Rank deficient lighting was accepted')
    n,valid=module.normals(np.zeros((3,1)));assert not valid[0]
counts={}; l2_max=0.; robust_max=0.
for stage in ['main','timing','few_lights']:
    for path in (root/'runs/extension_final_v4'/stage).glob('*_certificate.json'):
        c=json.loads(path.read_text()); method=path.name.split('_')[-2]
        counts[method]=counts.get(method,0)+1
        assert c['converged']
        for ch in c['chunks']:
            if method=='l2':
                val=ch['max_stationarity'];assert np.isfinite(val);l2_max=max(l2_max,val)
            else:
                val=ch['max_relative_gap'];assert np.isfinite(val) and -1e-8<=val<=1e-4
                robust_max=max(robust_max,val)
print(json.dumps(dict(passed=True,device='CPU',checks='Huber elimination and scaling; finite difference gradient; independent LP/BFGS/least squares; dual signs and feasibility; forced LP polish; rank and zero normal checks; historical certificate field audit',results=reports,historical=dict(counts=counts,l2_max_absolute_stationarity=l2_max,robust_max_recorded_gap=robust_max,l2_has_gap_gate=False)),indent=2))
