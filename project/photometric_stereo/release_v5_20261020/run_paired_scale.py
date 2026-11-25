"""Contemporaneous Huber stopping-scale control, additive and fixed eta."""
import argparse,json,csv,time,hashlib,platform
from pathlib import Path
import numpy as np
import torch
from experiment import load_object,save,append
from solvers import solve,evaluate
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--reference',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);ref=Path(a.reference)
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
objects=['bearPNG','buddhaPNG','catPNG','cowPNG','gobletPNG','harvestPNG','pot2PNG','readingPNG']
save(out/'frozen_protocol.json',{'objects':objects,'eta':.01,'tol':1e-4,'max_iter':30000,'chunk':8192,'repeats':3,'warmup':'1024 prefix pixels each scale perobject','order':'alternate legacy/matched by (object_index+repeat_index)%2','sole_difference':'matched_scale boolean; Huber iterates at same iteration count unchanged','timing_scope':'solve includes matrix preparation transfers certificate; excludes loading/preprocessing/evaluation/saving','no_threshold_selection':True,'reference':str(ref)})
save(out/'environment.json',{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'created':time.strftime('%Y-%m-%d %H:%M:%S'),'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}})
rows=[]
for oi,obj in enumerate(objects):
 L,Y,gt,mask,hashes=load_object(Path(a.data)/obj);assert hashes==json.loads((ref/f'{obj}_input_hashes.json').read_text());save(out/f'{obj}_input_hashes.json',hashes);Y/=np.maximum(np.median(abs(Y),axis=0),1e-6)
 for matched in [False,True]:solve(L,Y[:,:1024],'huber',.01,device='cuda:0',matched_scale=matched)
 for rep in range(3):
  order=[False,True] if (oi+rep)%2==0 else [True,False]
  for position,matched in enumerate(order):
   g,c=solve(L,Y,'huber',.01,device='cuda:0',matched_scale=matched);assert c['converged'];m,angles=evaluate(g,gt);name=f'{obj}_r{rep}_{"matched" if matched else "legacy"}'
   save(out/f'{name}_certificate.json',c);np.savez_compressed(out/f'{name}.npz',g=g,angles=angles)
   row={'object':obj,'repeat':rep,'position':position,'scale':'matched' if matched else 'legacy',**m,'seconds':c['seconds'],'converged':c['converged']};append(out,row);rows.append(row)
 save(out/'progress.json',{'objects_completed':oi+1})
summary={}
for scale in ['legacy','matched']:
 rr=[r for r in rows if r['scale']==scale];summary[scale]={'mean_object_median_seconds':float(np.mean([np.median([r['seconds'] for r in rr if r['object']==o]) for o in objects])),'macro_mae':float(np.mean([r['mae'] for r in rr])),'perobject':{o:{'median_seconds':float(np.median([r['seconds'] for r in rr if r['object']==o])),'mae':float(np.mean([r['mae'] for r in rr if r['object']==o]))} for o in objects}}
summary['matched_over_legacy_seconds']=summary['matched']['mean_object_median_seconds']/summary['legacy']['mean_object_median_seconds'];summary['max_object_mae_difference']=max(abs(summary['matched']['perobject'][o]['mae']-summary['legacy']['perobject'][o]['mae']) for o in objects);summary['all_input_hashes_match']=True
save(out/'summary.json',summary);save(out/'COMPLETE.json',{'solves':48,'all_converged':True})
