"""Frozen validation, complete main table, balanced repeated timings, nested light subsets."""
import csv,json,os,subprocess,time,traceback
from pathlib import Path
import numpy as np
import torch
from experiment import setup,real,load_object,save,run_case,append
from solvers import solve,evaluate
ROOT=Path('/data/comp9602_ps_20261017'); DATA=ROOT/'data/pmsData'; RUN=ROOT/'runs/extension_v3'
METHODS=['l2','l1','huber']; OBJECTS=['bearPNG','buddhaPNG','catPNG','cowPNG','gobletPNG','harvestPNG','pot2PNG','readingPNG']
def status(stage,**extra):
 save(ROOT/'controller_v3_status.json',{'stage':stage,'time':time.strftime('%Y-%m-%d %H:%M:%S'),'pid':os.getpid(),**extra})
 print('STAGE',stage,extra,flush=True)
def assert_complete(out):
 rows=list(csv.DictReader((out/'metrics.csv').open()))
 bad=[r for r in rows if r['converged']!='True']
 if bad: raise RuntimeError(f'{len(bad)} unconverged cases: '+str([(r['case'],r['method']) for r in bad]))
 return rows
try:
 assert json.loads((ROOT/'verification_v3_restart.json').read_text())['passed']
 assert json.loads((ROOT/'verification_v3_real_huber.json').read_text())['passed']
 out=setup(RUN)
 subset_indices={str(seed):{str(m):np.random.default_rng(seed).permutation(96)[:m].tolist() for m in [12,24,48]} for seed in range(5)}
 save(out/'frozen_protocol.json',{'validation':['ballPNG','pot1PNG'],'test':OBJECTS,'eta_candidates':[.01,.03,.1,.3,1.],'eta_rule':'minimum validation macro MAE; all candidates must converge','light_counts':[12,24,48,96],'seeds':list(range(5)),'subsets':subset_indices,'subset_policy':'nested within seed; identical indices for all objects and methods; median scale recomputed solely from available observations','timing_repetitions':3,'timing_order':'cyclic rotation of methods by object index and repeat index','timing_scope':'full solve call including lighting preparation, transfers, iterations, certificates; excludes image load, median scale, evaluation and saving','dtype':'float64','tolerance':1e-4,'max_iter':30000,'chunk':8192,'no_spatial_regularization':True})
 save(out/'gpu_start.json',{'snapshot':subprocess.check_output(['nvidia-smi'],text=True)})
 status('main_validation_and_test')
 main=setup(out/'main'); real(main,DATA)
 mainrows=assert_complete(main); eta=json.loads((main/'frozen_eta.json').read_text())['eta']
 # Assert validation candidates and all held-out test cases before new experiments.
 assert len(mainrows)==38
 status('repeated_timing',eta=eta)
 timing=setup(out/'timing')
 for oi,obj in enumerate(OBJECTS):
  L,Y,gt,mask,hashes=load_object(DATA/obj); Y=Y/np.maximum(np.median(abs(Y),axis=0),1e-6)
  # Warm every algorithm on identical prefix; excluded from records.
  for method in METHODS: solve(L,Y[:,:1024],method,eta,device='cuda:0')
  for rep in range(3):
   rotation=(oi+rep)%3; order=METHODS[rotation:]+METHODS[:rotation]
   for position,method in enumerate(order):
    g,cert=solve(L,Y,method,eta,device='cuda:0')
    metrics,_=evaluate(g,gt)
    ref=np.load(main/f'{obj}_{method}.npz')['g']
    maxdiff=float(np.max(abs(g-ref))); assert maxdiff<1e-8,(obj,method,maxdiff)
    save(timing/f'{obj}_r{rep}_{method}_certificate.json',cert)
    append(timing,{'case':obj,'repeat':rep,'position':position,'method':method,'eta':eta if method=='huber' else '',**metrics,'seconds':cert['seconds'],'max_scaled_normal_diff':maxdiff,'converged':cert['converged']})
    assert cert['converged']
  status('repeated_timing',completed_objects=oi+1,eta=eta)
 assert len(assert_complete(timing))==72
 save(timing/'COMPLETE.json',{'solves':72,'repetitions':3})
 status('few_lights',eta=eta)
 few=setup(out/'few_lights')
 for oi,obj in enumerate(OBJECTS):
  L,Y,gt,mask,hashes=load_object(DATA/obj); save(few/f'{obj}_input_hashes.json',hashes)
  for seed in range(5):
   for m in [12,24,48]:
    idx=subset_indices[str(seed)][str(m)]; light=L[idx]; cond=float(np.linalg.cond(light)); rank=int(np.linalg.matrix_rank(light)); assert rank==3
    for method in METHODS:
     row,g,angles=run_case(few,f'{obj}_m{m}_s{seed}',light,Y[idx],gt,method,eta,{'object':obj,'lights':m,'seed':seed,'condition':cond,'rank':rank})
     assert row['converged'],row
  status('few_lights',completed_objects=oi+1,eta=eta)
 assert len(assert_complete(few))==360
 save(few/'COMPLETE.json',{'solves':360,'objects':8,'seeds':5,'counts':[12,24,48],'baseline96':'../main'})
 save(out/'gpu_end.json',{'snapshot':subprocess.check_output(['nvidia-smi'],text=True)})
 save(out/'COMPLETE.json',{'main_solves':38,'timing_solves':72,'few_light_solves':360,'all_converged':True})
 status('complete',eta=eta)
except Exception as e:
 status('failed',error=str(e)); traceback.print_exc(); raise
