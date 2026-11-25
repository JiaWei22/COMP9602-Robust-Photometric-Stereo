"""Read-only comparison to legacy experiment; writes one new audit artifact."""
import argparse,json,csv,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--new',required=True);p.add_argument('--old',required=True);p.add_argument('--out',required=True);a=p.parse_args();n=Path(a.new);o=Path(a.old);dest=Path(a.out);assert not dest.exists();assert(n/'COMPLETE.json').exists()
checks=[]
for f in n.glob('*_input_hashes.json'):
 old=o/'main'/f.name;assert old.exists(),old; same=json.loads(f.read_text())==json.loads(old.read_text());assert same
 checks.append({'object':f.name.removesuffix('_input_hashes.json'),'all_input_hashes_match':same,'input_file_count':len(json.loads(f.read_text()))})
assert len(checks)==10
oldrows=list(csv.DictReader((o/'main/metrics.csv').open()));newrows=list(csv.DictReader((n/'timing/metrics.csv').open()));comparison=[]
for r in newrows:
 if r['repeat']!='0':continue
 prior=[q for q in oldrows if q['case']==r['object'] and q['method']==r['method']];assert len(prior)==1
 q=prior[0];assert q['evaluated_pixels']==r['evaluated_pixels'];assert q['invalid_gt_pixels']==r['invalid_gt_pixels']
 comparison.append({'object':r['object'],'method':r['method'],'old_mae':float(q['mae']),'new_mae':float(r['mae']),'mae_delta':float(r['mae'])-float(q['mae']),'evaluated_pixels':int(r['evaluated_pixels']),'invalid_gt_pixels':int(r['invalid_gt_pixels'])})
rep=[]
import numpy as np
for obj in sorted({r['object'] for r in newrows}):
 for method in ['l2','l1','huber']:
  ref=np.load(n/f'timing/{obj}_r0_{method}.npz')['g'];diff=max(float(abs(np.load(n/f'timing/{obj}_r{k}_{method}.npz')['g']-ref).max()) for k in [1,2]);assert diff<1e-8;rep.append({'object':obj,'method':method,'max_repeat_g_difference':diff})
dest.write_text(json.dumps({'passed':True,'legacy_root':str(o),'inputs':checks,'comparison':comparison,'repeat_determinism':rep},indent=2));print('PROVENANCE PASSED')
