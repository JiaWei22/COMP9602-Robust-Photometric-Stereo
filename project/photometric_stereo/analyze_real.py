"""Read-only audit of saved estimates; writes only a new analysis directory."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(exist_ok=False,parents=True)
rows=list(csv.DictReader((root/'metrics.csv').open())); tests=[r for r in rows if r['split']=='test']
methods=['l2','l1','huber']; objects=sorted(set(r['case'] for r in tests)); by={(r['case'],r['method']):r for r in tests}
assert len(tests)==24 and len(rows)==38 and len(objects)==8
assert json.loads((root/'COMPLETE.json').read_text())=={'test_solves':24,'validation_solves':14}
certs=[]; disagreements=[]; total=0
for obj in objects:
 geo=np.load(root/f'{obj}_geometry.npz'); mask=geo['mask']; gt=geo['truth']; norm=np.linalg.norm(gt,axis=0); valid=np.isfinite(gt).all(0)&(norm>1e-8); total+=int(valid.sum())
 ys,xs=np.where(mask); crop=(slice(max(0,ys.min()-5),min(mask.shape[0],ys.max()+6)),slice(max(0,xs.min()-5),min(mask.shape[1],xs.max()+6)))
 gtn=np.zeros_like(gt); gtn[:,valid]=gt[:,valid]/norm[valid]
 def rgb(n,ok):
  colors=np.clip((n.T+1)/2,0,1); colors[~ok]=1
  canvas=np.ones((*mask.shape,3)); canvas[mask]=colors; return canvas[crop]
 fig,axes=plt.subplots(2,4,figsize=(12,6),layout='constrained')
 axes[0,0].imshow(rgb(gtn,valid)); axes[0,0].set_title('Ground truth')
 axes[1,0].text(.5,.5,'Error scale: 0–60°\nWhite: outside object\nor invalid GT',ha='center',va='center',transform=axes[1,0].transAxes)
 ns={}
 for col,m in enumerate(methods,1):
  r=by[obj,m]; data=np.load(root/f'{obj}_{m}.npz'); g=data['g']; size=np.linalg.norm(g,axis=0); ok=np.isfinite(g).all(0)&(size>1e-12); n=np.zeros_like(g); n[:,ok]=g[:,ok]/size[ok]; ns[m]=n
  a=np.full(g.shape[1],np.nan); a[valid]=np.degrees(np.arccos(np.clip((n[:,valid]*gtn[:,valid]).sum(0),-1,1))); a[valid&~ok]=180
  assert np.allclose(a,data['angles'],atol=1e-8,equal_nan=True)
  for k,v in [('mae',np.nanmean(a)),('median',np.nanmedian(a)),('p90',np.nanpercentile(a,90)),('failure_rate',(~ok[valid]).mean())]: assert abs(v-float(r[k]))<1e-8,(obj,m,k)
  assert int(r['evaluated_pixels'])==int(valid.sum())
  c=json.loads((root/f'{obj}_{m}_certificate.json').read_text()); unc=sum(round(x.get('unconverged_fraction',0)*x['pixels']) for x in c['chunks'])
  certs.append({'object':obj,'method':m,'converged':c['converged'],'unconverged_pixels':unc,'max_relative_gap':max(x.get('max_relative_gap',0) for x in c['chunks']),'max_iterations':max(x['iterations'] for x in c['chunks'])})
  axes[0,col].imshow(rgb(n,ok)); axes[0,col].set_title(m.upper()+(' *' if not c['converged'] else ''))
  amap=np.full(mask.shape,np.nan); amap[mask]=a
  im=axes[1,col].imshow(amap[crop],cmap='magma',vmin=0,vmax=60)
  axes[1,col].set_title(f'MAE {float(r["mae"]):.2f}°')
 for ax in axes.ravel(): ax.axis('off')
 fig.colorbar(im,ax=axes[1,1:].tolist(),fraction=.025,pad=.015,label='Angular error (degrees)')
 fig.suptitle(obj.removesuffix('PNG')+' — * iteration limit reached for some pixels')
 fig.savefig(out/f'{obj}_cropped.png',dpi=160); plt.close(fig)
 angle=np.degrees(np.arccos(np.clip((ns['l1'][:,valid]*ns['huber'][:,valid]).sum(0),-1,1)))
 disagreements.append({'object':obj,'mean_angle_between_l1_huber':float(angle.mean()),'p90':float(np.percentile(angle,90))})
agg={m:{k:float(np.mean([float(by[o,m][k]) for o in objects])) for k in ['mae','median','p90','seconds','below_11.25','failure_rate']} for m in methods}
report={'recomputed_metrics_passed':True,'test_objects':objects,'valid_test_pixels':total,'aggregate':agg,'certificates':certs,'normal_disagreement':disagreements,'validation':[r for r in rows if r['split']=='validation'],'protocol':json.loads((root/'protocol.json').read_text()),'frozen_eta':json.loads((root/'frozen_eta.json').read_text())}
(out/'audit.json').write_text(json.dumps(report,indent=2))
with (out/'test_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(tests[0]));w.writeheader();w.writerows(tests)
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained'); x=np.arange(len(objects)); colors=['#377eb8','#ff7f00','#4daf4a']
for j,m in enumerate(methods): axes[0].bar(x+(j-1)*.25,[float(by[o,m]['mae']) for o in objects],.25,label=m.upper(),color=colors[j])
axes[0].set_xticks(x,[o.removesuffix('PNG') for o in objects],rotation=35);axes[0].set_ylabel('Mean angular error (degrees)');axes[0].legend(); axes[0].set_title('Eight held-out objects (Huber partly unconverged)')
for j,m in enumerate(methods):
 axes[1].scatter([float(by[o,m]['seconds']) for o in objects],[float(by[o,m]['mae']) for o in objects],label=m.upper(),c=colors[j],alpha=.7)
axes[1].set_xscale('log');axes[1].set_xlabel('Recorded solve time (s, log scale)');axes[1].set_ylabel('Mean angular error (degrees)');axes[1].set_title('Single-run timing; solver-specific comparison'); axes[1].legend()
fig.savefig(out/'overview.png',dpi=160);plt.close(fig)
eta=report['frozen_eta']['validation_mae']; fig,ax=plt.subplots(figsize=(6,4),layout='constrained');ax.plot([float(x) for x in eta],list(eta.values()),'o-');ax.set_xscale('log');ax.set_xlabel('Huber threshold η');ax.set_ylabel('Validation macro MAE (degrees)');ax.set_title('Two validation objects; no test tuning');ax.grid(alpha=.25);fig.savefig(out/'validation_eta.png',dpi=160);plt.close(fig)
print(json.dumps({'metrics_audit':'PASS','valid_test_pixels':total,'aggregate':agg,'unconverged_pixels':sum(c['unconverged_pixels'] for c in certs),'normal_disagreement':disagreements},indent=2))
