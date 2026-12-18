"""Photo-only inference for frozen 5.6 segmentation. No development or evaluation photo caches."""
from freeze56 import *
from signals43 import masks as anatomy_masks
import argparse
def run(path,dest,device):
    protocol()
    stable,agreement=stable56()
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
    cfg53=check53()
    cfgv=get(R53/'verifier_selection.json')
    assert cfgv['verifier']==sha(V53/'done.json')
    vm=loadv53(device)
    pb=predict44(load53(device),x,device)
    layers=layers53(a,x,valid,feats,shape,pb)
    choice=check531()
    tiny=predict531(load531(device),rgb,device)
    plan,primary=check54()
    info=dict(source=sha(path),selection=sha(RES54/'seed_choice.json'),primary=primary,baseline='AC',
        centers=a['centers'].tolist(),review=a['center_review_reasons'],device=device)
    trial=get(RES54/'limit_selection.json')
    assert trial['code']==sha(D54/'limit54.py') and trial['source']==sha(RES54/'seed_choice.json')
    limited={};fields={};ed_maps={};controls={}
    info.update(version=stable['version'],primary=stable['main'],baseline=stable['baseline'],stable_digest=sha(D56/'stable.json'))
    info['selection']=sha(R55/'selection.json')
    for g,experts,ed in [('aligned',(responses['raw'],dark,responses['ABC']),scores[KEYS45.index('ED')]),
                          ('native',[v.astype('float16') for v in values],native)]:
        t=make52(a,path,feats,experts,ed,g)
        prob=probability52(trees[g],t)
        field=f if g=='aligned' else fraw
        base=full52(field.shape,t,choose52(t,prob,'balanced',params))
        idx,vals=sparse53(resize53(layers,a,shape,g),field,base,g)
        src=dict(idx=idx,**vals)
        ix,mat=desc53(src,g,a,feats,x,shape)
        z=verify_prob53(vm,mat,device)
        inp=signals531(base,ix,mat,z,map531(a,tiny,g),field,g)
        full_ed=np.full(field.shape,-32768,np.int16)
        if g=='aligned':full_ed[field]=ed
        else:full_ed=ed
        pos,raw54=signals54(inp,full_ed,field)
        limited[g]=(field.shape,pos,[raw54[k] for k in LEVELS])
        if g=='native':
            level=choose_limit54(sizes54(raw54,int(field.sum())),trial['selection']['cap'])
        fields[g]=field
        ed_maps[g]=full_ed
        controls[g]={k:pos[raw54[k]] for k in HIGH}
    del layers,raw54
    info['limit_level']=level
    mode=stable['mode'];arm=stable['arm']
    ctx55=heads55(network55('context',device),context55(x),device,'context')
    micro55=heads55(network55('micro',device),inputs531(rgb),device,'micro')
    for g,(dims,pos,masks) in limited.items():
        def binary(indices):
            t=np.zeros(dims,bool)
            t.ravel()[indices]=True
            return t
        def output(name,mask):
            Image.fromarray(np.uint8(mask)*255).save(dest/(name+'_'+g+'.png'),compress_level=1)
        for name,pts in controls[g].items():output(name,binary(pts))
        prev=binary(pos[masks[level]])
        output('limit',prev)
        final=prev.copy()
        info[g]=dict(prior_pixels=int(prev.sum()),branches={})
        if arm!='base':
            rec=compute55(a,shape,g,fields[g],prev,ed_maps[g],ctx55,micro55)
            for profile in stable['profiles']:
                profile_mode,profile_arm=profile.split('_')
                masks55=picks55(agreement,profile_mode,rec['z'])
                pred=prev|binary(rec['idx'][union55(masks55,profile_arm)])
                output(profile,pred)
            sets=picks55(agreement,mode,rec['z'])
            for name in arm:
                extra=binary(rec['idx'][sets[name]])
                output('added_'+name,extra)
                info[g]['branches'][name]=int(extra.sum())
                final|=extra
        assert not (prev&~final).any() and not (final&~fields[g]).any()
        info[g].update(pixels=int(final.sum()),added=int((final&~prev).sum()))
        output('stable',final)
        if g=='native':
            overlay=rgb.copy()
            overlay[final]=.30*overlay[final]+.70*np.array([0,238,222])
            Image.fromarray(overlay).save(dest/'stable_overlay.png',compress_level=2)
            new=final&~prev
            overlay[new]=.30*rgb[new]+.70*np.array([255,73,155])
            Image.fromarray(overlay).save(dest/'changes.png',compress_level=2)
    save(dest/'summary.json',info)
    print('Saved',dest)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    run(args.image,args.output,args.device)
