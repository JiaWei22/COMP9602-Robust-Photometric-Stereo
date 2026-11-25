import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); rows=list(csv.DictReader((root/'metrics.csv').open()))
assert len(rows)==180 and (root/'COMPLETE.json').exists()
fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
summary=[]
for ax,sigma in zip(axes,[0,.01,.03]):
    for method in ['l2','l1','huber']:
        means=[]; stds=[]
        for p in [0,.1,.2,.3]:
            group=[r for r in rows if r['method']==method and float(r['sigma'])==sigma and float(r['outliers'])==p]
            assert len(group)==5
            values=[float(r['mae']) for r in group]
            means.append(np.mean(values)); stds.append(np.std(values,ddof=1))
            summary.append({'sigma':sigma,'outliers':p,'method':method,'mae_mean':float(means[-1]),'mae_seed_std':float(stds[-1]),'converged_cases':sum(r['converged']=='True' for r in group),'cases':5})
        ax.errorbar([0,10,20,30],means,yerr=stds,marker='o',label=method.upper(),capsize=3)
    ax.set_title(f'Gaussian noise σ={sigma}'); ax.set_xlabel('Outlier observations (%)'); ax.grid(alpha=.25)
axes[0].set_ylabel('Mean angular error (degrees)'); axes[-1].legend(); fig.tight_layout()
fig.savefig(root/'synthetic_comparison.png',dpi=180)
(root/'summary.json').write_text(json.dumps(summary,indent=2))
print('cases',len(rows),'not_converged',sum(r['converged']!='True' for r in rows))
