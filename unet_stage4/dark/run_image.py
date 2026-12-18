"""Single image from the native JPEG, with the same calibrated baseline, no label inputs."""
from score44 import *
import argparse
def run(path,dest,device):
    protocol()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Choose an empty output folder')
    cfg=get(R44/'selection.json')
    assert cfg['baseline']==sha(RESULT/'selection.json') and cfg['model']==sha(MODEL44/'net.pt')
    assert cfg['inference']==sha(D44/'infer44.py')
    fb.init()
    upstream=fb.sg.bridge.Upstream(device=device)
    a=upstream.run(path)
    del upstream
    c=fb.sg.bridge.aligned_quality(a,a['center_decision'],fb.sg.bridge.REF)
    with Image.open(path) as im:
        shape=im.size
        x,info=features(np.array(im.convert('RGB')))
    f=a['fov']
    net=load(A,device)
    stage=fb.pca.predict(a,c)
    _,first=fb.encode(a,c,stage,shape)
    s1=images_to_scores(net,np.concatenate([x,first],2),device)
    field=map_to_field(s1,info,shape,a['matrix'],f)
    _,z=next(fb.rebuild(a,c,field,['both']))
    _,second=fb.encode(a,c,z,shape)
    raw=images_to_scores(fx.old.verified_net('fit_all',device),x,device)
    s2=images_to_scores(net,np.concatenate([x,second],2),device)
    s=np.stack((raw,s1,s2),axis=2)
    ctx=np.concatenate([x,first,second,masks(a,shape,info)],axis=2)
    responses,orig=apply(model(device),(a,info,shape,ctx,s),device,'full')
    x,score,valid=inputs(path,a)
    p=predict44(load44(device),x,device)
    arms=arms44(np.where(valid,np.clip(score*4,0,254),255).astype('uint8'),np.rint(p*65535)/65535.)
    projected=project44(arms,a,shape)
    dest.mkdir(exist_ok=True,parents=True)
    base=np.zeros_like(f)
    base[f]=responses['ABC']>.675
    out=dict(fov=f,matrix=a['matrix'],centers=a['centers'],base=base,ABC=responses['ABC'],**projected)
    stats={}
    for mode,cuts in cfg['cuts'].items():
        for k,v in projected.items():
            mask=base.copy()
            mask[f]|=v>cuts[k]
            tag=mode+'_'+k
            out[tag]=mask
            stats[tag]=dict(area=int(mask.sum()),extra=int(mask.sum()-base.sum()),cut=cuts[k])
            if mode=='matched':
                rgb=a['normalized'].copy()
                rgb[~f]=0
                rgb[base]=.35*rgb[base]+.65*np.array([0,235,242])
                add=mask&~base
                rgb[add]=.2*rgb[add]+.8*np.array([255,80,150])
                Image.fromarray(np.uint8(rgb)).save(dest/(tag+'_overlay.png'))
                Image.fromarray(np.uint8(mask)*255).save(dest/(tag+'_mask.png'))
    w,h,l,b=info
    native_base=cv2.resize(orig['ABC'][b:b+h,l:l+w],shape,interpolation=cv2.INTER_LINEAR)>.675
    k=cfg['primary']
    extra=cv2.resize(arms[k],shape,interpolation=cv2.INTER_LINEAR)>cfg['cuts']['matched'][k]
    Image.fromarray(np.uint8(native_base|extra)*255).save(dest/'native_mask.png')
    Image.fromarray(np.uint8(extra&~native_base)*255).save(dest/'native_added.png')
    np.savez_compressed(dest/'outputs.npz',**out)
    save(dest/'summary.json',dict(source=sha(path),selection=sha(R44/'selection.json'),model=cfg['model'],device=device,
      primary=k,centers=a['centers'].tolist(),review=a['center_review_reasons'],stats=stats,archive=sha(dest/'outputs.npz')))
    print('Saved',dest)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    run(args.image,args.output,args.device)
