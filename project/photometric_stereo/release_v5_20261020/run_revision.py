"""New runs only; validation is frozen before test access. No legacy output writes."""
import argparse, json, time, hashlib, platform
from pathlib import Path
import numpy as np
import torch
from experiment import load_object, save, append
from solvers import solve, evaluate

p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',required=True); p.add_argument('--device',default='cuda:0'); a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True,exist_ok=False); data=Path(a.data)
torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
methods=['l2','l1','huber']; objects=['bearPNG','buddhaPNG','catPNG','cowPNG','gobletPNG','harvestPNG','pot2PNG','readingPNG']
grid=[.001,.003,.01,.03,.1,.3,1.]
protocol={'validation':['ballPNG','pot1PNG'],'test':objects,'eta_grid':grid,'selection':'minimum equal-object validation MAE; ascending eta breaks ties; all candidates must converge before freeze','matched_scale':True,'gap':'(P-D)/(eta+abs(P)+abs(D)) for Huber; (P-D)/(1+abs(P)+abs(D)) for L1','objective':'Huber/eta and L1, same minimizers; algorithms unchanged','preprocessing':'uint16/65535; RGB channel intensity correction, RGB average, per-pixel median absolute intensity floor 1e-6','tolerance':1e-4,'max_iter':30000,'L1_ADMM_cap':30000,'L1_fallback':'none; fail clearly if uncertified','primary_eta':.01,'selected_eta_arm':'Huber only, separate from primary scale control','chunk':8192,'timing_repetitions':3,'warmup_pixels':1024,'timing_order':'cyclic per object and repeat','timing_scope':'solve call including preparation/transfers/certificates; no LP in this protocol, excluding loading/scaling/evaluation/save','diagnostic_pixels':1024,'diagnostic_seed':9602,'diagnostic_tolerances':[1e-3,1e-4,1e-5],'diagnostic_selection':'uniform foreground sample before examining GT/errors; same indices methods/tolerances','dtype':'float64','device':a.device,'no_test_tuning':True,'legacy_results':'preserved independently; new protocol is a sensitivity follow-up'}
save(out/'frozen_protocol.json',protocol)
save(out/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0) if a.device.startswith('cuda') else None,'created':time.strftime('%Y-%m-%d %H:%M:%S'),'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}})
def load(obj):
 L,Y,gt,mask,hashes=load_object(data/obj); save(out/f'{obj}_input_hashes.json',hashes)
 return L,Y/np.maximum(np.median(abs(Y),axis=0),1e-6),gt

def run(folder,name,L,Y,gt,method,eta,tol=1e-4,**metadata):
 g,c=solve(L,Y,method,eta,device=a.device,tol=tol,matched_scale=True)
 m,angles=evaluate(g,gt); save(folder/f'{name}_{method}_certificate.json',c)
 np.savez_compressed(folder/f'{name}_{method}.npz',g=g,angles=angles)
 row={'case':name,'method':method,'eta':eta if method=='huber' else '', 'tolerance':tol,**metadata,**m,'seconds':c['seconds'],'converged':c['converged']}; append(folder,row)
 if not c['converged']: raise RuntimeError('Unconverged solve; cannot claim complete: '+str(row))
 return row

validation=out/'validation'; validation.mkdir(); scores={eta:[] for eta in grid}
for obj in protocol['validation']:
 L,Y,gt=load(obj)
 for eta in grid: scores[eta].append(run(validation,f'{obj}_eta{eta}',L,Y,gt,'huber',eta)['mae'])
eta=min(grid,key=lambda k:np.mean(scores[k])); save(out/'frozen_eta.json',{'eta':eta,'validation_macro_mae':{k:float(np.mean(v)) for k,v in scores.items()},'boundary_selected':eta in (grid[0],grid[-1]),'test_not_yet_loaded':True,'time':time.strftime('%Y-%m-%d %H:%M:%S')})
# No test input has been read before the frozen eta above.
selected_eta=eta; eta=.01
timing=out/'timing'; timing.mkdir(); diagnostics=out/'diagnostics'; diagnostics.mkdir(); sensitivity=out/'selected_eta_sensitivity'; sensitivity.mkdir()
for oi,obj in enumerate(objects):
 L,Y,gt=load(obj)
 for method in methods: solve(L,Y[:,:1024],method,eta,device=a.device,matched_scale=True)
 for rep in range(3):
  r=(oi+rep)%3
  for position,method in enumerate(methods[r:]+methods[:r]): run(timing,f'{obj}_r{rep}',L,Y,gt,method,eta,object=obj,repeat=rep,position=position)
 if selected_eta != eta: run(sensitivity,obj,L,Y,gt,'huber',selected_eta,object=obj)
 indices=np.sort(np.random.default_rng(9602).choice(Y.shape[1],min(1024,Y.shape[1]),replace=False)); np.save(diagnostics/f'{obj}_indices.npy',indices)
 for tol in protocol['diagnostic_tolerances']:
  for method in ['l1','huber']: run(diagnostics,f'{obj}_tol{tol}',L,Y[:,indices],gt[:,indices],method,eta,tol,object=obj,pixels=len(indices))
 save(out/'progress.json',{'objects_completed':oi+1,'selected_eta':selected_eta})
save(out/'COMPLETE.json',{'validation_solves':14,'timing_solves':72,'diagnostic_solves':48,'selected_eta_sensitivity_solves':8 if selected_eta != .01 else 0,'all_converged':True})
