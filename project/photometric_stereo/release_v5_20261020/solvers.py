"""Independent convex regression solvers; no spatial terms or learned components."""
import time
import numpy as np
import torch

def soft(x, threshold):
    return torch.sign(x) * torch.clamp(torch.abs(x)-threshold, min=0)

def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize()

def solve(L, Y, method, eta=.1, device='cpu', tol=1e-4, max_iter=30000, chunk=8192, matched_scale=False, l1_admm_cap=30000, lp_polish=False):
    """Returns scaled normals and per-chunk primal/dual certificates, float64.
    All norm penalties are elementwise. L1 uses scaled ADMM (beta=1).
    Huber uses accelerated gradient on QR-whitened coordinates (same loss).
    """
    if method == "l1": max_iter=min(max_iter,l1_admm_cap)
    sync(device); start=time.perf_counter()
    L = torch.as_tensor(L, dtype=torch.float64, device=device)
    if L.ndim != 2 or L.shape[1] != 3 or torch.linalg.matrix_rank(L) != 3:
        raise ValueError('Lighting must be a full rank m x 3 matrix')
    if eta <= 0: raise ValueError('eta must be positive')
    P = torch.linalg.pinv(L)
    if method == "huber":
        Q, R = torch.linalg.qr(L, mode="reduced")
    results, records = [], []
    for j in range(0,Y.shape[1],chunk):
        y=torch.as_tensor(Y[:,j:j+chunk],dtype=torch.float64,device=device)
        g=P@y; history=[]
        if method=='l2':
            r=y-L@g
            record={'iterations':1,'converged':True,'max_stationarity':float((L.T@r).abs().max())}
        else:
            e=torch.zeros_like(y); u=torch.zeros_like(y)
            if method == "huber":
                x=Q.T@y; z=x.clone(); momentum=torch.ones(y.shape[1],dtype=y.dtype,device=device)
            for it in range(1,max_iter+1):
                if method=='huber':
                    # f(X)=sum h_eta(Y-QX); grad is 1-Lipschitz since Q.T Q=I.
                    # X=RG is an invertible reparameterization, not a new model.
                    xn=z+Q.T@torch.clamp(y-Q@z,min=-eta,max=eta)
                    tn=(1+(1+4*momentum**2)**.5)/2
                    restart=((z-xn)*(xn-x)).sum(0)>0
                    z=xn+torch.where(restart,0.,(momentum-1)/tn)*(xn-x)
                    x=xn; momentum=torch.where(restart,1.,tn)
                    if it%25==0 or it==max_iter:
                        g=torch.linalg.solve_triangular(R,x,upper=True)
                elif method=='l1':
                    g=P@(y-e-u)
                    prev=e
                    e=soft(y-L@g-u,1.)
                    u=u+L@g+e-y
                else: raise ValueError(method)
                if it%25==0 or it==max_iter:
                    r=y-L@g
                    if method=='huber':
                        # primal evaluated at optimal E for current G
                        eopt=soft(r,eta)
                        primal=(.5*(r-eopt)**2+eta*eopt.abs()).sum(0)
                        v=r-eopt; bound=eta
                    else:
                        primal=r.abs().sum(0)
                        v=-u; bound=1.
                    v=v-L@(P@v)
                    v=v/torch.clamp(v.abs().amax(0)/bound,min=1.)
                    dual=(y*v).sum(0)
                    if method=='huber': dual-=.5*(v*v).sum(0)
                    gap=(primal-dual)/((eta if matched_scale and method=="huber" else 1.)+primal.abs()+dual.abs())
                    if float(gap.min()) < -1e-8: raise RuntimeError('Invalid negative dual gap')
                    worst=float(gap.max()); fraction=float((gap>tol).double().mean())
                    history.append({'iteration':it,'elapsed_seconds':time.perf_counter()-start,'max_relative_gap':worst,'mean_relative_gap':float(gap.mean()),'unconverged_fraction':fraction})
                    if worst <= tol: break
            polished=[]
            if method=='l1' and worst>tol and lp_polish:
                # Solve only uncertified pixels as exact LPs, keeping the same loss.
                from scipy.optimize import linprog
                lc=L.cpu().numpy(); yc=y.cpu().numpy(); m=lc.shape[0]
                constraints=np.vstack([np.hstack([lc,-np.eye(m)]),np.hstack([-lc,-np.eye(m)])])
                bad=torch.where(gap>tol)[0].cpu().tolist()
                for k in bad:
                    fit=linprog(np.r_[np.zeros(3),np.ones(m)],A_ub=constraints,b_ub=np.r_[yc[:,k],-yc[:,k]],bounds=[(None,None)]*3+[(0,None)]*m,method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
                    if not fit.success: raise RuntimeError(fit.message)
                    dual_lp=fit.ineqlin.marginals[:m]-fit.ineqlin.marginals[m:]
                    g[:,k]=torch.as_tensor(fit.x[:3],dtype=y.dtype,device=device)
                    v[:,k]=torch.as_tensor(dual_lp,dtype=y.dtype,device=device)
                v=v-L@(P@v); v=v/torch.clamp(v.abs().amax(0),min=1.)
                primal=(y-L@g).abs().sum(0); dual=(y*v).sum(0)
                gap=(primal-dual)/((eta if matched_scale and method=="huber" else 1.)+primal.abs()+dual.abs())
                if float(gap.min()) < -1e-8: raise RuntimeError('Invalid LP dual gap')
                worst=float(gap.max()); fraction=float((gap>tol).double().mean())
                polished=bad
                history.append({'iteration':it,'phase':'HiGHS LP polish','elapsed_seconds':time.perf_counter()-start,'max_relative_gap':worst,'mean_relative_gap':float(gap.mean()),'unconverged_fraction':fraction})
            record={'iterations':it,'converged':worst<=tol,'max_relative_gap':worst,'unconverged_fraction':fraction,'history':history,'lp_polished_pixels':len(polished),'lp_polished_indices_within_chunk':polished}
            if method=='l1' and not polished:
                record.update(primal_residual=float(torch.linalg.norm(L@g+e-y)),dual_residual=float(torch.linalg.norm(L.T@(e-prev))))
        record.update(start_pixel=j,pixels=y.shape[1])
        records.append(record); results.append(g.cpu().numpy())
    sync(device)
    return np.concatenate(results,axis=1), {'seconds':time.perf_counter()-start,'chunks':records,'converged':all(r['converged'] for r in records),'matched_scale':matched_scale,'objective_scale':(1./eta if matched_scale and method=='huber' else 1.),'dtype':'float64','device':device,'tol':tol,'max_iter':max_iter,'algorithm':{'l2':'SVD pseudoinverse','l1':f'ADMM beta=1 max{l1_admm_cap}; LP polish={lp_polish}','huber':'QR-preconditioned accelerated gradient with per-pixel gradient restart'}[method]}

def normals(g):
    length=np.linalg.norm(g,axis=0)
    valid=np.isfinite(g).all(0)&(length>1e-12)
    n=np.zeros_like(g); n[:,valid]=g[:,valid]/length[valid]
    return n, valid

def evaluate(g, truth):
    n, valid=normals(g)
    length=np.linalg.norm(truth,axis=0)
    common=np.isfinite(truth).all(0)&(length>1e-8)
    if not common.any(): raise ValueError('No valid ground-truth normals')
    angles=np.full(g.shape[1],np.nan)
    gt=truth[:,common]/length[common]
    angle=np.degrees(np.arccos(np.clip((n[:,common]*gt).sum(0),-1,1)))
    angle[~valid[common]]=180.
    angles[common]=angle
    return {'mae':float(angle.mean()),'median':float(np.median(angle)),'p90':float(np.percentile(angle,90)),'failure_rate':float((~valid[common]).mean()),'evaluated_pixels':int(common.sum()),'invalid_gt_pixels':int((~common).sum()),**{f'below_{t}':float((angle<t).mean()) for t in [11.25,22.5,30]}}, angles
