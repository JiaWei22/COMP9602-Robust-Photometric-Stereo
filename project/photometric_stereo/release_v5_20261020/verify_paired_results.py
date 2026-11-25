"""Independent pair audit; does not overwrite any experiment result."""
import argparse,json,csv
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('paired');p.add_argument('primary');p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.paired);primary=Path(a.primary);dest=Path(a.out);assert not dest.exists();assert(root/'COMPLETE.json').exists()
rows=list(csv.DictReader((root/'metrics.csv').open()));assert len(rows)==48;assert all(r['converged']=='True' for r in rows)
pe=json.loads((primary/'environment.json').read_text());env=json.loads((root/'environment.json').read_text());assert pe['source_sha256']['solvers.py']==env['source_hashes']['solvers.py']
checks=[]
for obj in sorted({r['object'] for r in rows}):
 assert json.loads((root/f'{obj}_input_hashes.json').read_text())==json.loads((primary/f'{obj}_input_hashes.json').read_text())
 for rep in range(3):
  c={s:json.loads((root/f'{obj}_r{rep}_{s}_certificate.json').read_text()) for s in ['legacy','matched']}
  assert len(c['legacy']['chunks'])==len(c['matched']['chunks'])
  assert all(b['iterations']>=x['iterations'] for x,b in zip(c['legacy']['chunks'],c['matched']['chunks']))
  for scale in ['legacy','matched']:
   x=np.load(root/f'{obj}_r{rep}_{scale}.npz')['g'];ref=np.load(root/f'{obj}_r0_{scale}.npz')['g'];assert np.max(abs(x-ref))<1e-8
   if scale=='matched':assert np.max(abs(x-np.load(primary/f'timing/{obj}_r0_huber.npz')['g']))<1e-8
  checks.append({'object':obj,'repeat':rep,'legacy_total_iterations':sum(x['iterations'] for x in c['legacy']['chunks']),'matched_total_iterations':sum(x['iterations'] for x in c['matched']['chunks'])})
dest.write_text(json.dumps({'passed':True,'same_solver_sha256':env['source_hashes']['solvers.py'],'input_hashes_match':True,'repeat_estimates_match':True,'matched_estimates_match_primary':True,'matched_never_stops_earlier':True,'checks':checks},indent=2));print('PAIRED AUDIT PASSED')
