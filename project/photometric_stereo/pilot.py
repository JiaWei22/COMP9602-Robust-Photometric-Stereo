from pathlib import Path
import json,numpy as np
from experiment import load_object
from solvers import solve,evaluate
L,Y,truth,mask,_=load_object('/data/comp9602_ps_20261017/data/pmsData/ballPNG')
Y=Y[:,::32]; truth=truth[:,::32]
scale=np.maximum(np.median(abs(Y),axis=0),1e-6)
report={'shape':list(mask.shape),'pixels':Y.shape[1],'lighting_condition':float(np.linalg.cond(L)),'results':{}}
for method in ['l2','l1','huber']:
 g,cert=solve(L,Y/scale,method,device='cuda:0'); stats,_=evaluate(g,truth)
 report['results'][method]={'metrics':stats,'certificate':cert}
 print(method,stats,'converged',cert['converged'],flush=True)
Path('/data/comp9602_ps_20261017/ball_pilot.json').write_text(json.dumps(report,indent=2))
