import hashlib,json,sys
from pathlib import Path
import numpy as np
from experiment import load_object
root=Path(sys.argv[1]); manifest=json.loads((root/'source_manifest.json').read_text())
for item in manifest['files']:
    p=root/item['path']
    assert p.stat().st_size==item['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p)
info=[]
for folder in sorted((root/'pmsData').iterdir()):
    if not folder.is_dir(): continue
    L,Y,truth,mask,_=load_object(folder)
    assert np.isfinite(Y).all()
    valid=np.isfinite(truth).all(0)&(np.linalg.norm(truth,axis=0)>1e-8)
    assert valid.any()
    info.append({'object':folder.name,'images':len(L),'shape':list(mask.shape),'pixels':int(mask.sum()),'invalid_gt_pixels':int((~valid).sum()),'lighting_rank':int(np.linalg.matrix_rank(L)),'lighting_condition':float(np.linalg.cond(L)),'min_intensity':float(Y.min()),'max_intensity':float(Y.max()),'tiny_scale_pixels':int((np.median(abs(Y),axis=0)<1e-6).sum())})
    print(info[-1],flush=True)
assert len(info)==10
(root/'READY.json').write_text(json.dumps({'verified_files':len(manifest['files']),'objects':info,'commit':manifest['commit']},indent=2))
print('DATA READY',flush=True)
