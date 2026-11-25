import csv,json,os,time,traceback
from pathlib import Path
import numpy as np
from experiment import setup,load_object,save,run_case
ROOT=Path('/data/comp9602_ps_20261017'); OLD=ROOT/'runs/extension_v3'; FINAL=ROOT/'runs/extension_final_v4'; DATA=ROOT/'data/pmsData'
def status(stage,**extra):
 save(ROOT/'controller_v4_status.json',{'stage':stage,'time':time.strftime('%Y-%m-%d %H:%M:%S'),'pid':os.getpid(),**extra});print(stage,extra,flush=True)
try:
 assert json.loads((ROOT/'verification_v4_lp.json').read_text())['passed']
 for stage,count in [('main',38),('timing',72)]:
  rows=list(csv.DictReader((OLD/stage/'metrics.csv').open()));assert len(rows)==count and all(r['converged']=='True' for r in rows)
 final=setup(FINAL)
 (final/'main').symlink_to(OLD/'main',target_is_directory=True)
 (final/'timing').symlink_to(OLD/'timing',target_is_directory=True)
 protocol=json.loads((OLD/'frozen_protocol.json').read_text())
 protocol['few_light_solver_amendment']={'reason':'ADMM 30000 iterations left 3 pixels uncertified in first 12-light pilot; preserve failed pilot','l1':'ADMM 3000 iterations, then independent HiGHS LP on uncertified pixels only; certify all final primal and dual values','other_methods':'unchanged from v3','tolerance':1e-4,'test_retuning':False,'reused_main_timing':'extension_v3; original ADMM for these stages'}
 save(final/'frozen_protocol.json',protocol)
 eta=json.loads((final/'main/frozen_eta.json').read_text())['eta']; few=setup(final/'few_lights'); objects=protocol['test']
 for oi,obj in enumerate(objects):
  status('few_lights',object=obj,completed_objects=oi,eta=eta)
  L,Y,gt,mask,hashes=load_object(DATA/obj);save(few/f'{obj}_input_hashes.json',hashes)
  for seed in range(5):
   for n in [12,24,48]:
    idx=protocol['subsets'][str(seed)][str(n)];light=L[idx];cond=float(np.linalg.cond(light));rank=int(np.linalg.matrix_rank(light));assert rank==3
    for method in ['l2','l1','huber']:
     row,_,_=run_case(few,f'{obj}_m{n}_s{seed}',light,Y[idx],gt,method,eta,{'object':obj,'lights':n,'seed':seed,'condition':cond,'rank':rank})
     assert row['converged'],row
 rows=list(csv.DictReader((few/'metrics.csv').open()));assert len(rows)==360 and all(r['converged']=='True' for r in rows)
 save(few/'COMPLETE.json',{'solves':360,'objects':8,'seeds':5,'counts':[12,24,48],'baseline96':'../main'})
 save(final/'COMPLETE.json',{'main_solves':38,'timing_solves':72,'few_light_solves':360,'all_converged':True,'main_timing_source':'extension_v3'})
 status('complete',eta=eta)
except Exception as e:
 status('failed',error=str(e));traceback.print_exc();raise
