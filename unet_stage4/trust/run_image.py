"""Replay stage 4.3 on an unannotated native image without photo caches."""
from measure43 import *
import argparse
def run(path,dest,device):
    protocol()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Choose an empty output folder')
    cfg=get(RESULT/'selection.json')
    assert cfg['protocol']==sha(T/'design.json') and cfg['code']==sha(T/'measure43.py')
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
    responses,_=apply(model(device),(a,info,shape,ctx,s),device,'full')
    dest.mkdir(exist_ok=True,parents=True)
    out=dict(centers=a['centers'],matrix=a['matrix'],fov=f,**responses)
    for k in ['vessel_factor','agreement_factor','trust_raw','trust_first','trust_second','effective_second']:
        t=np.zeros(f.shape,'uint8')
        t[f]=np.uint8(255*np.clip(responses[k],0,1))
        Image.fromarray(t).save(dest/(k+'.png'))
    stats={}
    for k in METHODS:
        stats[k]={}
        for mode in MODES:
            threshold=cfg['cuts'][mode][k]
            prefix=k+'_'+mode
            mask=out[prefix+'_mask']=np.zeros_like(f)
            mask[f]=responses[k]>threshold
            stats[k][mode]=dict(cut=threshold,area=int(mask.sum()),fraction=float(mask[f].mean()))
            Image.fromarray(np.uint8(mask)*255).save(dest/(prefix+'_mask.png'))
            rgb=a['normalized'].copy()
            rgb[~f]=0
            rgb[mask]=.35*rgb[mask]+.65*np.array([0,235,242])
            Image.fromarray(np.uint8(rgb)).save(dest/(prefix+'_overlay.png'))
    np.savez_compressed(dest/'outputs.npz',**out)
    save(dest/'summary.json',dict(source=sha(path),selection=sha(RESULT/'selection.json'),model=sha(GATE/'net.pt'),device=device,
      centers=a['centers'].tolist(),review=a['center_review_reasons'],stats=stats,archive=sha(dest/'outputs.npz')))
    print('Saved',dest)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    run(args.image,args.output,args.device)
