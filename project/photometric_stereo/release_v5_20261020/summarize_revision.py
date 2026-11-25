"""Aggregate completed new protocol only; refuses partial results."""
import csv,json,argparse
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.run);out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
assert (root/'COMPLETE.json').exists()
rows=list(csv.DictReader((root/'timing/metrics.csv').open())); assert len(rows)==72 and all(r['converged']=='True' for r in rows)
summary={}
for method in ['l2','l1','huber']:
 rr=[r for r in rows if r['method']==method];objects=sorted({r['object'] for r in rr});sec=[np.median([float(r['seconds']) for r in rr if r['object']==o]) for o in objects]
 summary[method]={'macro_mae':float(np.mean([np.mean([float(r['mae']) for r in rr if r['object']==o]) for o in objects])),'mean_object_median_seconds':float(np.mean(sec)),'objects':{o:{'median_seconds':float(sec[i]),'mae':float(np.mean([float(r['mae']) for r in rr if r['object']==o]))} for i,o in enumerate(objects)}}
summary['l1_huber_time_ratio']=summary['l1']['mean_object_median_seconds']/summary['huber']['mean_object_median_seconds']
sens=list(csv.DictReader((root/'selected_eta_sensitivity/metrics.csv').open())) if (root/'selected_eta_sensitivity/metrics.csv').exists() else []
summary['selected_eta_test_macro_mae']=float(np.mean([float(r['mae']) for r in sens])) if sens else summary['huber']['macro_mae']
summary['counts']=json.loads((root/'COMPLETE.json').read_text())
summary['input_hash_files']=[f.name for f in root.glob('*_input_hashes.json')]
diagrows=list(csv.DictReader((root/'diagnostics/metrics.csv').open()));summary['diagnostics']={}
for method in ['l1','huber']:
 summary['diagnostics'][method]={}
 for tol in [1e-3,1e-4,1e-5]:
  rr=[r for r in diagrows if r['method']==method and float(r['tolerance'])==tol]; gaps=[max(c['max_relative_gap'] for c in json.loads((root/f'diagnostics/{r["case"]}_{method}_certificate.json').read_text())['chunks']) for r in rr]
  summary['diagnostics'][method][str(tol)]={'macro_mae':float(np.mean([float(r['mae']) for r in rr])),'mean_seconds':float(np.mean([float(r['seconds']) for r in rr])),'max_final_gap':float(max(gaps)),'solves':len(rr)}
provenance=json.loads((root/'provenance_verification.json').read_text());summary['provenance_passed']=provenance['passed'];summary['legacy_comparison']=provenance['comparison'];summary['repeat_determinism']=provenance['repeat_determinism']
summary['selected_eta']=json.loads((root/'frozen_eta.json').read_text());(out/'summary.json').write_text(json.dumps(summary,indent=2))
fig,axes=plt.subplots(1,2,figsize=(7,2.2))
for method,color in [('l1','#db6b2a'),('huber','#287eb0')]:
 for obj,style in [('bearPNG','-'),('harvestPNG','--')]:
  cert=json.loads((root/f'diagnostics/{obj}_tol0.0001_{method}_certificate.json').read_text()); h=cert['chunks'][0]['history']
  axes[0].semilogy([x['iteration'] for x in h],[max(x['max_relative_gap'],1e-16) for x in h],style,color=color,label=f'{obj[:-3]} {method.upper()}')
axes[0].axhline(1e-4,color='gray',linestyle=':',lw=1);axes[0].set_xlabel('Iteration');axes[0].set_ylabel('Maximum scaled gap');axes[0].legend(fontsize=6)
diag=list(csv.DictReader((root/'diagnostics/metrics.csv').open()))
for method,color in [('l1','#db6b2a'),('huber','#287eb0')]:
 tol=[1e-3,1e-4,1e-5]; sec=[np.mean([float(r['seconds']) for r in diag if r['method']==method and float(r['tolerance'])==t]) for t in tol];axes[1].plot(range(3),sec,'o-',label=method.upper(),color=color)
axes[1].set_xticks(range(3),['$10^{-3}$','$10^{-4}$','$10^{-5}$']);axes[1].set_xlabel('Scaled-gap tolerance');axes[1].set_ylabel('Mean subset solve time (s)');axes[1].legend(fontsize=7)
for ax in axes: ax.tick_params(labelsize=7);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(out/'convergence.pdf',bbox_inches='tight');fig.savefig(out/'convergence.png',dpi=220,bbox_inches='tight')
print(json.dumps(summary,indent=2))
