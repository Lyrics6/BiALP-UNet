"""Photo-only inference with stage 4.5 heads. No development or evaluation photo caches."""
from native45 import *
from signals43 import masks as anatomy_masks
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
    ctx=np.concatenate([x,first,second,anatomy_masks(a,shape,info)],axis=2)
    responses,orig=apply(model(device),(a,info,shape,ctx,s),device,'full')
    x,score,valid=inputs(path,a)
    p=predict44(load44(device),x,device)
    arms=arms44(np.where(valid,np.clip(score*4,0,254),255).astype('uint8'),np.rint(p*65535)/65535.)
    dark=project44({'soft':arms['soft']},a,shape)['soft']
    cfg45=get(R45/'selection.json')
    assert cfg45['design']==sha(D45/'design.json') and cfg45['inference']==sha(D45/'infer45.py')
    assert get(D45/'design.json')['features']==sha(D45/'features45.py')
    feats=build45(a,c,stage,responses['raw'],dark,responses['ABC'])
    nets=[load45(j,device) for j in range(4)]
    scores=predict45(nets,feats,device)
    masks=dict(base=responses['ABC']>.675,standard=(responses['ABC']>.675)|(dark>.518),strict=(responses['ABC']>.675)|(dark>.575))
    masks.update({k:z>cfg45['cuts'][k] for k,z in zip(KEYS45,scores)})
    dest.mkdir(exist_ok=True,parents=True)
    w,h,l,b=info
    native=(orig['raw'][b:b+h,l:l+w],arms['soft'],orig['ABC'][b:b+h,l:l+w])
    pred=dense45(a,feats,native,shape,selected45(nets,CHECK45),CHECK45,cfg45,device)
    fraw=raw_fov45(a,shape)
    standard=((cv2.resize(native[2],shape)>.675)|(cv2.resize(native[1],shape)>.518))&fraw
    pred['standard']=standard
    with Image.open(path) as im:rgb=np.asarray(im.convert('RGB'))
    for k,v in pred.items():
        Image.fromarray(np.uint8(v)*255).save(dest/(k+'_native_mask.png'))
        out=rgb.copy()
        out[v]=.30*out[v]+.70*np.array([0,243,221])
        Image.fromarray(out).save(dest/(k+'_overlay.png'))
    main=pred[cfg45['primary']]
    out=rgb.copy()
    for v,color in [(main&standard,[0,225,222]),(main&~standard,[255,73,155]),(standard&~main,[255,198,48])]:
        out[v]=.25*out[v]+.75*np.array(color)
    Image.fromarray(out).save(dest/'changes.png')
    np.savez_compressed(dest/'outputs.npz',matrix=a['matrix'],centers=a['centers'],fov=f,scores=scores,**masks)
    save(dest/'summary.json',dict(primary=cfg45['primary'],selection=sha(R45/'selection.json'),device=device,source=sha(path),
        aligned_pixels={k:int(v.sum()) for k,v in masks.items()},native_pixels={k:int(v.sum()) for k,v in pred.items()},
        centers=a['centers'].tolist(),review=a['center_review_reasons'],archive=sha(dest/'outputs.npz')))
    print('Saved',dest)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    run(args.image,args.output,args.device)
