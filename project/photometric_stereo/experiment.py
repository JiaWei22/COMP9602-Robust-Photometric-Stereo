"""Reproducible comparison runner. Existing run directories are never reused."""
import argparse, csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from solvers import solve, evaluate, normals

def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2))

def setup(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    save(out/'environment.json',{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'created':time.strftime('%Y-%m-%d %H:%M:%S'),'pid':os.getpid(),'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}})
    return out

def append(out,row):
    f=out/'metrics.csv'; new=not f.exists()
    with f.open('a',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row))
        if new: writer.writeheader()
        writer.writerow(row)
    print(json.dumps(row),flush=True)

def run_case(out,name,L,Y,gt,method,eta=.1,metadata=None):
    # Same scale for every method, computed solely from observations.
    scale=np.maximum(np.median(np.abs(Y),axis=0),1e-6)
    g,cert=solve(L,Y/scale,method,eta=eta,device='cuda:0')
    metrics,angles=evaluate(g,gt)
    row={'case':name,'method':method,'eta':eta if method=='huber' else '',**(metadata or {}),**metrics,'seconds':cert['seconds'],'converged':cert['converged']}
    save(out/(name+'_'+method+'_certificate.json'),cert)
    np.savez_compressed(out/(name+'_'+method+'.npz'),g=g,angles=angles)
    append(out,row)
    return row,g,angles

def synthetic(out):
    config={'pixels':10000,'lights':96,'seeds':list(range(5)),'noise':[0,.01,.03],'outlier_fraction':[0,.1,.2,.3],'eta':.1,'outlier_amplitude':[.3,1.], 'model':'linear; lights and normals within 25 degrees of +z so no attached shadows','tol':1e-4,'max_iter':30000,'dtype':'float64','chunk':8192}
    save(out/'config.json',config)
    for seed in config['seeds']:
        rng=np.random.default_rng(seed)
        def cone(n):
            az=rng.uniform(0,2*np.pi,n); c=rng.uniform(np.cos(np.deg2rad(25)),1,n); s=np.sqrt(1-c*c)
            return np.stack([s*np.cos(az),s*np.sin(az),c])
        L=cone(96).T; gt=cone(config['pixels']); rho=rng.uniform(.5,1,(1,gt.shape[1]))
        clean=L@(gt*rho); noise=rng.normal(size=clean.shape)
        selector=rng.random(clean.shape); amplitude=rng.uniform(.3,1.,clean.shape)
        np.savez_compressed(out/f'synthetic_seed{seed}.npz',L=L,gt=gt,rho=rho,noise=noise,selector=selector,amplitude=amplitude)
        for sigma in config['noise']:
            for p in config['outlier_fraction']:
                Y=clean+sigma*noise+(selector<p)*amplitude
                name=f's{seed}_noise{sigma}_p{p}'
                for method in ['l2','l1','huber']:
                    run_case(out,name,L,Y,gt,method,metadata={'seed':seed,'sigma':sigma,'outliers':p})
    save(out/'COMPLETE.json',{'cases':180})

def load_object(folder):
    import cv2
    from scipy.io import loadmat
    folder=Path(folder)
    L=np.loadtxt(folder/'light_directions.txt'); intensity=np.loadtxt(folder/'light_intensities.txt')
    if L.shape[0]==3 and L.shape[1]!=3: L=L.T
    if intensity.shape[0]==3 and intensity.shape[1]!=3: intensity=intensity.T
    files=(folder/'filenames.txt').read_text().split()
    assert L.shape==intensity.shape==(len(files),3)
    assert np.all(intensity>0) and np.allclose(np.linalg.norm(L,axis=1),1,atol=1e-3)
    mask=cv2.imread(str(folder/'mask.png'),cv2.IMREAD_UNCHANGED)
    if mask.ndim==3: mask=mask[...,0]
    mask=mask>0
    # GT does not affect preprocessing or estimation mask.
    mat=loadmat(folder/'Normal_gt.mat')
    candidates=[v for k,v in mat.items() if not k.startswith('__') and isinstance(v,np.ndarray) and v.shape==(*mask.shape,3)]
    assert len(candidates)==1,list(mat)
    truth=candidates[0][mask].T.astype(np.float64)
    Y=np.empty((len(files),int(mask.sum())),np.float64)
    hashes={}
    for i,file in enumerate(files):
        path=folder/file; raw=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        assert raw is not None and raw.dtype==np.uint16 and raw.shape==(*mask.shape,3),(path,None if raw is None else (raw.dtype,raw.shape))
        rgb=raw[...,::-1].astype(np.float64)/65535.
        Y[i]=(rgb[mask]/intensity[i]).mean(axis=1)
        hashes[file]=hashlib.sha256(path.read_bytes()).hexdigest()
    for file in ['mask.png','light_directions.txt','light_intensities.txt','filenames.txt','Normal_gt.mat']:
        hashes[file]=hashlib.sha256((folder/file).read_bytes()).hexdigest()
    return L,Y,truth,mask,hashes

def figure(out,name,mask,truth,estimates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    def image(n):
        x=np.ones((*mask.shape,3)); colors=np.clip((n.T+1)/2,0,1); colors[~np.isfinite(n).all(0)|(np.linalg.norm(n,axis=0)<1e-8)]=1; x[mask]=colors; return x
    tn=truth/np.maximum(np.linalg.norm(truth,axis=0,keepdims=True),1e-12)
    axes[0,0].imshow(image(tn)); axes[0,0].set_title('Ground truth')
    axes[1,0].axis('off')
    for col,(method,(g,angles)) in enumerate(estimates.items(),1):
        axes[0,col].imshow(image(normals(g)[0])); axes[0,col].set_title(method.upper())
        a=np.full(mask.shape,np.nan); a[mask]=angles
        im=axes[1,col].imshow(a,cmap='magma',vmin=0,vmax=60); axes[1,col].set_title(f'MAE {np.nanmean(angles):.2f}°')
        fig.colorbar(im,ax=axes[1,col],fraction=.045,label='Angular error (degrees)')
    for ax in axes.ravel(): ax.axis('off')
    fig.tight_layout(); fig.savefig(out/f'{name}_comparison.png',dpi=150); plt.close(fig)

def real(out,data):
    folders={p.name:p for p in Path(data).glob('*') if (p/'light_directions.txt').exists()}
    validation=['ballPNG','pot1PNG']; test=sorted(set(folders)-set(validation))
    assert all(x in folders for x in validation) and len(test)==8,list(folders)
    candidates=[.01,.03,.1,.3,1.]
    save(out/'protocol.json',{'validation':validation,'test':test,'eta_candidates':candidates,'preprocessing':'uint16/65535; per-channel intensity division; RGB mean; per-pixel median abs scaling','dtype':'float64','tol':1e-4,'max_iter':30000,'chunk':8192,'spatial_regularization':False,'invalid_prediction_error':180,'test_tuning':False})
    scores={eta:[] for eta in candidates}
    for obj in validation:
        L,Y,truth,mask,hashes=load_object(folders[obj]); save(out/f'{obj}_input_hashes.json',hashes)
        valid=np.isfinite(truth).all(0)&(np.linalg.norm(truth,axis=0)>1e-8)
        assert valid.any(),'No valid GT; cannot evaluate'
        save(out/f'{obj}_evaluation_mask.json',{'valid_gt_pixels':int(valid.sum()),'invalid_gt_pixels':int((~valid).sum())})
        for method in ['l2','l1']:
            run_case(out,obj,L,Y,truth,method,metadata={'split':'validation'})
        for eta in candidates:
            row,_,_=run_case(out,f'{obj}_eta{eta}',L,Y,truth,'huber',eta,{'split':'validation'})
            scores[eta].append(row['mae'])
    selected=min(candidates,key=lambda x:np.mean(scores[x]))
    save(out/'frozen_eta.json',{'eta':selected,'validation_mae':{x:float(np.mean(v)) for x,v in scores.items()},'rule':'minimum equal-object validation MAE; ascending eta breaks ties'})
    main=[]
    for obj in test:
        L,Y,truth,mask,hashes=load_object(folders[obj]); save(out/f'{obj}_input_hashes.json',hashes)
        common=np.isfinite(truth).all(0)&(np.linalg.norm(truth,axis=0)>1e-8)
        assert common.any()
        save(out/f'{obj}_evaluation_mask.json',{'valid_gt_pixels':int(common.sum()),'invalid_gt_pixels':int((~common).sum())})
        np.savez_compressed(out/f'{obj}_geometry.npz',mask=mask,truth=truth,L=L)
        estimates={}
        for method in ['l2','l1','huber']:
            row,g,angle=run_case(out,obj,L,Y,truth,method,selected,{'split':'test'})
            main.append(row); estimates[method]=(g,angle)
        figure(out,obj,mask,truth,estimates)
    save(out/'summary.json',{method:{'macro_mae':float(np.mean([r['mae'] for r in main if r['method']==method])),'all_converged':all(r['converged'] for r in main if r['method']==method)} for method in ['l2','l1','huber']})
    save(out/'COMPLETE.json',{'test_solves':24,'validation_solves':14})

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('mode',choices=['synthetic','real']); parser.add_argument('--out',required=True); parser.add_argument('--data')
    args=parser.parse_args(); out=setup(args.out)
    if args.mode=='synthetic': synthetic(out)
    else: real(out,args.data)
