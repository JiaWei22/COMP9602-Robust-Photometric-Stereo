import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=False)
def rows(stage): return list(csv.DictReader((root/stage/'metrics.csv').open()))
main=rows('main'); timing=rows('timing'); few=rows('few_lights'); methods=['l2','l1','huber']
assert len(main)==38 and len(timing)==72 and len(few)==360
assert all(r['converged']=='True' for r in main+timing+few)
protocol=json.loads((root/'frozen_protocol.json').read_text()); objects=protocol['test']
assert json.loads((root/'COMPLETE.json').read_text())['all_converged']
by={(r['case'],r['method']):r for r in main if r['split']=='test'}
for obj in objects:
 assert json.loads((root/'main'/f'{obj}_input_hashes.json').read_text())==json.loads((root/'few_lights'/f'{obj}_input_hashes.json').read_text())
certificate_summary={}
for stage in ['main','timing','few_lights']:
 cs=[json.loads(p.read_text()) for p in (root/stage).glob('*_certificate.json')]
 assert len(cs)=={'main':38,'timing':72,'few_lights':360}[stage]
 assert all(c['converged'] for c in cs)
 certificate_summary[stage]={'cases':len(cs),'max_gap':max(x.get('max_relative_gap',0) for c in cs for x in c['chunks']),'max_iterations':max(x['iterations'] for c in cs for x in c['chunks']),'lp_polished_pixel_solves':sum(x.get('lp_polished_pixels',0) for c in cs for x in c['chunks'])}
for r in few:
 obj=r['object']; n=int(r['lights']); seed=int(r['seed']); idx=protocol['subsets'][str(seed)][str(n)]
 assert len(idx)==n and len(set(idx))==n and int(r['rank'])==3
 # Recompute angular error from saved G and shared GT, not only stored angles.
 geo=np.load(root/'main'/f'{obj}_geometry.npz'); assert abs(np.linalg.cond(geo['L'][idx])-float(r['condition']))<1e-10; gt=geo['truth']; length=np.linalg.norm(gt,axis=0); valid=np.isfinite(gt).all(0)&(length>1e-8)
 f=np.load(root/'few_lights'/f'{r["case"]}_{r["method"]}.npz');g=f['g'];size=np.linalg.norm(g,axis=0);ok=np.isfinite(g).all(0)&(size>1e-12)
 normal=np.zeros_like(g);normal[:,ok]=g[:,ok]/size[ok]
 a=np.full(g.shape[1],np.nan);a[valid]=np.degrees(np.arccos(np.clip((normal[:,valid]*gt[:,valid]/length[valid]).sum(0),-1,1)));a[valid&~ok]=180
 assert np.allclose(a,f['angles'],atol=1e-8,equal_nan=True)
 assert abs(np.nanmean(a)-float(r['mae']))<1e-8
 assert abs(np.nanmedian(a)-float(r['median']))<1e-8
 assert abs(np.nanpercentile(a,90)-float(r['p90']))<1e-8
 assert abs((~ok[valid]).mean()-float(r['failure_rate']))<1e-8
for r in timing:
 assert float(r['max_scaled_normal_diff'])<1e-8
 assert abs(float(r['mae'])-float(by[r['case'],r['method']]['mae']))<1e-8
frozen=json.loads((root/'main/frozen_eta.json').read_text());scores=frozen['validation_mae']
assert float(min(scores,key=lambda x:scores[x]))==frozen['eta']
aggregates={m:{key:float(np.mean([float(by[o,m][key]) for o in objects])) for key in ['mae','median','p90','below_11.25','failure_rate']} for m in methods}
times=[]
for o in objects:
 for m in methods:
  v=[float(r['seconds']) for r in timing if r['case']==o and r['method']==m];assert len(v)==3
  times.append({'object':o,'method':m,'seconds':v,'median':float(np.median(v)),'min':min(v),'max':max(v)})
timeagg={m:float(np.mean([r['median'] for r in times if r['method']==m])) for m in methods}
light=[]
for m in methods:
 for n in [12,24,48,96]:
  if n==96:
   v=[aggregates[m]['mae']]; sd=None
  else:
   v=[float(np.mean([float(r['mae']) for r in few if r['method']==m and int(r['lights'])==n and int(r['seed'])==s])) for s in range(5)]
   assert all(len([r for r in few if r['method']==m and int(r['lights'])==n and int(r['seed'])==s])==8 for s in range(5))
   sd=float(np.std(v,ddof=1))
  light.append({'method':m,'lights':n,'macro_mae':float(np.mean(v)),'std_across_seeds':sd,'seed_macro_values':v})
few_by={(r['object'],int(r['lights']),int(r['seed']),r['method']):float(r['mae']) for r in few}
pairwise={}
for method in ['l1','huber']:
 differences=[few_by[o,n,seed,'l2']-few_by[o,n,seed,method] for o in objects for n in [12,24,48] for seed in range(5)]
 pairwise[method]={'better_than_l2_cases':sum(d>0 for d in differences),'total_cases':len(differences),'worst_difference_degrees':min(differences),'best_difference_degrees':max(differences)}
summary={'few_pairwise':pairwise,'main':aggregates,'timing_macro_mean_of_object_medians':timeagg,'timing_per_object':times,'few_lights':light,'certificates':certificate_summary,'frozen_eta':frozen,'audit':'470 cases certified; few-light G angles recomputed; repeated estimates match main; fixed seed indices/ranks verified','counts':{'main':len(main),'timing':len(timing),'few_lights':len(few)}}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
colors=['#377eb8','#e67e22','#36a064'];fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
for m,c in zip(methods,colors):
 v=[x for x in light if x['method']==m];axes[0].errorbar([x['lights'] for x in v],[x['macro_mae'] for x in v],yerr=[x['std_across_seeds'] or 0 for x in v],marker='o',capsize=4,label=m.upper(),color=c)
axes[0].set_xticks([12,24,48,96]);axes[0].set_xlabel('Number of lights');axes[0].set_ylabel('Macro MAE (degrees)');axes[0].set_title('8 objects; ±1 SD over 5 subset seeds\n96 lights: deterministic reference');axes[0].legend();axes[0].grid(alpha=.2)
x=np.arange(8)
for i,(m,c) in enumerate(zip(methods,colors)):
 v=[r for r in times if r['method']==m]; med=np.array([r['median'] for r in v]);lo=med-np.array([r['min'] for r in v]);hi=np.array([r['max'] for r in v])-med
 axes[1].errorbar(x+(i-1)*.15,med,yerr=[lo,hi],fmt='o',capsize=3,label=m.upper(),color=c)
axes[1].set_xticks(x,[o.removesuffix('PNG') for o in objects],rotation=40);axes[1].set_yscale('log');axes[1].set_ylabel('Full solve call (seconds, log scale)');axes[1].set_title('3 repetitions: median and min–max');axes[1].legend()
fig.savefig(out/'lights_and_timing.png',dpi=170);plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(15,7),layout='constrained')
for ax,o in zip(axes.ravel(),objects):
 for m,c in zip(methods,colors):
  means=[];sds=[]
  for n in [12,24,48]:
   values=[float(r['mae']) for r in few if r['object']==o and r['method']==m and int(r['lights'])==n];means.append(np.mean(values));sds.append(np.std(values,ddof=1))
  means.append(float(by[o,m]['mae']));sds.append(0)
  ax.errorbar([12,24,48,96],means,yerr=sds,marker='o',capsize=3,label=m.upper(),color=c)
 ax.set_title(o.removesuffix('PNG'));ax.set_xticks([12,24,48,96]);ax.set_xlabel('Lights');ax.set_ylabel('MAE (degrees)');ax.grid(alpha=.2)
axes[0,0].legend();fig.savefig(out/'lights_per_object.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4),layout='constrained');ax.plot([float(x) for x in scores],list(scores.values()),'o-');ax.set_xscale('log');ax.set_xlabel('Huber threshold η');ax.set_ylabel('Validation macro MAE (degrees)');ax.set_title('All candidates certified; fixed original grid');ax.grid(alpha=.2);fig.savefig(out/'validation_eta_v3.png',dpi=160);plt.close(fig)
print(json.dumps({'main':aggregates,'times':timeagg,'few':light,'certificates':certificate_summary},indent=2))
