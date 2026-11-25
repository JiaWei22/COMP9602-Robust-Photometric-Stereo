"""Rebuild paper figures/tables from frozen experiment outputs; never edits sources."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext
P=Path(__file__).resolve().parent; R=P.parent/'results/extension_final_v4'; F=P/'figures'; T=P/'tables'
S=json.loads((R/'analysis/summary.json').read_text()); rows=list(csv.DictReader((R/'main/metrics.csv').open())); rows=[r for r in rows if r['split']=='test']; B={(r['case'],r['method']):r for r in rows}; objects=sorted({r['case'] for r in rows}); methods=['l2','l1','huber']; names=['L2','L1','Huber']; colors=['#4477AA','#EE7733','#228833']
plt.rcParams.update({'font.size':8.5,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
# Main table: no winner bolding for numerically negligible differences.
lines=[r'\begin{tabular}{lrrr}',r'\toprule',r'Object & L2 & L1 & Huber \\',r'\midrule']
for o in objects: lines.append(o.removesuffix('PNG').capitalize()+' & '+' & '.join(f'{float(B[o,m]["mae"]):.2f}' for m in methods)+r' \\')
lines += [r'\midrule','Macro MAE ($^\\circ$) & '+' & '.join(f'{S["main"][m]["mae"]:.2f}' for m in methods)+r' \\','Solve time (s) & '+' & '.join(f'{S["timing_macro_mean_of_object_medians"][m]:.3f}' for m in methods)+r' \\',r'\bottomrule',r'\end{tabular}']
(T/'main_results.tex').write_text('\n'.join(lines)+'\n')
# Full-width compact comparison plot. Markers retain true x-coordinates; no artificial jitter.
fig,axs=plt.subplots(1,2,figsize=(7,2.35),gridspec_kw={'width_ratios':[1.3,1]},layout='constrained')
for m,n,c,mk,ls in zip(methods,names,colors,['o','s','^'],['-','--',':']):
 d=sorted([x for x in S['few_lights'] if x['method']==m],key=lambda x:x['lights']); x=[v['lights'] for v in d]; y=[v['macro_mae'] for v in d]
 axs[0].plot(x,y,marker=mk,ms=4,linestyle=ls,lw=1.25,color=c,label=n,markerfacecolor='white' if m=='l1' else c,zorder=3 if m=='l1' else 2)
 axs[0].errorbar(x[:3],y[:3],yerr=[v['std_across_seeds'] for v in d[:3]],fmt='none',ecolor=c,capsize=2,lw=.9,alpha=.85)
axs[0].set(xlabel='Number of lights',ylabel='Macro MAE (degrees)',xticks=[12,24,48,96],ylim=(14.8,19.05)); axs[0].legend(loc='upper right',ncol=3,handlelength=1.5,columnspacing=.7); axs[0].grid(alpha=.18); axs[0].set_title('(a) Accuracy versus available light count',loc='left',pad=8)
for j,(m,c) in enumerate(zip(methods,colors)):
 d=[x for x in S['timing_per_object'] if x['method']==m]; med=[x['median'] for x in d]; offsets=np.linspace(-.13,.13,len(d))
 axs[1].scatter(j+offsets,med,s=16,color=c,alpha=.65,zorder=2)
 agg=S['timing_macro_mean_of_object_medians'][m]; axs[1].scatter(j,agg,marker='_',s=300,lw=2.3,color='black',zorder=4); axs[1].annotate(f'{agg:.3f}',(j,agg),xytext=(0,10),textcoords='offset points',ha='center',fontsize=8)
axs[1].set(yscale='log',ylabel='Solve time (s; logarithmic scale)',xticks=range(3),xticklabels=names,ylim=(.005,40),xlim=(-.45,2.45)); axs[1].grid(axis='y',alpha=.18); axs[1].set_title('(b) Repeated 96-light solve timing',loc='left',pad=8)
fig.savefig(F/'accuracy_timing.pdf');fig.savefig(F/'accuracy_timing.png',dpi=300);plt.close(fig)
# Qualitative: chosen easy-ish robustness example and known hard geometry, never random selection.
fig=plt.figure(figsize=(7,7.05)); gs=fig.add_gridspec(6,4,left=.045,right=.90,bottom=.065,top=.95,hspace=.20,wspace=.045,height_ratios=[1,.7,1,.7,1,.7]); im=None
for oi,o in enumerate(['bearPNG','cowPNG','harvestPNG']):
 geo=np.load(F/'figdata'/f'{o}_geometry.npz'); mask=geo['mask']; gt=geo['truth']; norm=np.linalg.norm(gt,axis=0); valid=np.isfinite(gt).all(0)&(norm>1e-8); gtn=np.zeros_like(gt);gtn[:,valid]=gt[:,valid]/norm[valid]; yy,xx=np.where(mask); crop=(slice(yy.min()-3,yy.max()+4),slice(xx.min()-3,xx.max()+4))
 def rgb(n,ok):
  rgb=np.ones((*mask.shape,3)); colors=np.clip((n.T+1)/2,0,1);colors[~ok]=1;rgb[mask]=colors;return rgb[crop]
 ax=fig.add_subplot(gs[oi*2,0]);ax.imshow(rgb(gtn,valid));ax.axis('off');ax.text(-.13,.5,o.removesuffix('PNG').capitalize(),rotation=90,va='center',ha='center',transform=ax.transAxes,fontsize=9)
 if oi==0:ax.set_title('Ground truth',pad=4)
 ax=fig.add_subplot(gs[oi*2+1,0]);ax.axis('off');ax.text(.5,.5,'Angular error\n$0$--$60^\\circ$\n(clipped display)',ha='center',va='center',fontsize=8)
 for j,(m,n) in enumerate(zip(methods,names),1):
  raw=np.load(F/'figdata'/f'{o}_{m}.npz');g=raw['g'];length=np.linalg.norm(g,axis=0);ok=np.isfinite(g).all(0)&(length>1e-12);nn=np.zeros_like(g);nn[:,ok]=g[:,ok]/length[ok]
  a=np.full(g.shape[1],np.nan);a[valid]=np.degrees(np.arccos(np.clip((nn[:,valid]*gtn[:,valid]).sum(0),-1,1)));a[valid&~ok]=180;assert np.allclose(a,raw['angles'],atol=1e-8,equal_nan=True); assert abs(np.nanmean(a)-float(B[o,m]['mae']))<1e-8
  ax=fig.add_subplot(gs[oi*2,j]);ax.imshow(rgb(nn,ok));ax.axis('off')
  if oi==0:ax.set_title(n,pad=4)
  amap=np.full(mask.shape,np.nan);amap[mask]=a;ax=fig.add_subplot(gs[oi*2+1,j]); im=ax.imshow(amap[crop],cmap='magma',vmin=0,vmax=60);ax.axis('off');ax.text(.5,-.03,f'{np.nanmean(a):.2f}°',transform=ax.transAxes,ha='center',va='top',fontsize=8)
cax=fig.add_axes([.92,.16,.012,.64]);fig.colorbar(im,cax=cax,ticks=[0,20,40,60]);cax.set_ylabel('')
fig.savefig(F/'qualitative.png',dpi=300);fig.savefig(F/'qualitative.pdf',dpi=300);plt.close(fig)
files=[R/'main/metrics.csv',R/'analysis/summary.json']+sorted((F/'figdata').glob('*.npz'))
(F/'source_manifest.json').write_text(json.dumps({str(f.relative_to(P.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
print('Saved table, accuracy_timing.pdf (7 x 2.35 in), qualitative.png/pdf (7 x 7.05 in).')
