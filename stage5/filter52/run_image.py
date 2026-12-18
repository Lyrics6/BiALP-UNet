"""Photo-only inference with stage 5.2 region filters. No development or evaluation photo caches."""
from summary52 import *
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
    params=check52()
    trees=load52(params)
    w,h,l,b=info
    values=(orig['raw'][b:b+h,l:l+w],arms['soft'],orig['ABC'][b:b+h,l:l+w])
    with torch.inference_mode():
        fraw=raw_fov45(a,shape)
        native=np.full(fraw.shape,-32768,np.int16)
        native[fraw]=query45(a,feats,values,shape,np.nonzero(fraw),selected45(nets,['ED']),device)[0]
    dest.mkdir(exist_ok=True,parents=True)
    with Image.open(path) as im:rgb=np.asarray(im.convert('RGB'))
    info=dict(source=sha(path),selection=sha(R52/'selection.json'),primary=params['primary'],supplement=EXTRA52,
        centers=a['centers'].tolist(),review=a['center_review_reasons'],device=device)
    for g,experts,ed in [('aligned',(responses['raw'],dark,responses['ABC']),scores[KEYS45.index('ED')]),
                          ('native',[v.astype('float16') for v in values],native)]:
        t=make52(a,path,feats,experts,ed,g)
        prob=probability52(trees[g],t)
        info[g]={}
        for k in ALL52:
            flags=choose52(t,prob,k,params)
            pred=full52(f.shape if g=='aligned' else fraw.shape,t,flags)
            if k=='base':base=pred.copy()
            info[g][k]=dict(pixels=int(pred.sum()),removed=int((base&~pred).sum()),added=int((pred&~base).sum()))
            Image.fromarray(np.uint8(pred)*255).save(dest/(k+'_'+g+'.png'),compress_level=1)
            if g=='native' and k in ['AD','ABD','ABCD','ABCD_safe','balanced']:
                out=rgb.copy()
                for mask,color in [(base&pred,[0,238,222]),(base&~pred,[255,198,48]),(~base&pred,[255,73,155])]:
                    out[mask]=.25*out[mask]+.75*np.array(color)
                Image.fromarray(out).save(dest/(k+'_changes.png'),compress_level=2)
    save(dest/'summary.json',info)
    print('Saved',dest)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    run(args.image,args.output,args.device)
