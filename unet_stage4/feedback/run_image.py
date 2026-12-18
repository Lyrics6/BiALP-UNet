"""Run a one-round feedback ablation on an original photo, without annotated masks or cached scores."""
from infer42 import *
import feedback42 as fb
import argparse
def run(path,dest,device):
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Choose an empty folder')
    freeze()
    cfg=get(HERE/'results/selection.json')
    assert cfg['design']==sha(HERE/'design.json') and cfg['scoring']==sha(HERE/'scoring42.py')
    init()
    stage=sg.bridge.Upstream(device=device)
    a=stage.run(path)
    del stage
    c=sg.bridge.aligned_quality(a,a['center_decision'],sg.bridge.REF)
    with Image.open(path) as im:
        shape=im.size
        x,info=features(np.array(im.convert('RGB')))
    f=a['fov']
    net=load(A,device)
    z=fb.pca.predict(a,c)
    initial_pca,ctx=encode(a,c,z,shape)
    base=mapping(net,device,x,info,ctx,shape,a)
    dest.mkdir(exist_ok=True,parents=True)
    out=dict(centers=a['centers'],fov=f,matrix=a['matrix'],base=base,base_pca=initial_pca)
    def background(key,z):
        bg=np.uint8(np.clip(np.rint(z['background']),0,255))
        bg[~f]=0
        Image.fromarray(bg).save(dest/(key+'_background.png'))
    background('base',z)
    out['gain']=multiplier(a,base)
    gain=np.uint8(np.clip((1-out['gain'])*255,0,255))
    gain[~f]=0
    Image.fromarray(gain).save(dest/'downweight.png')
    for k,new in rebuild(a,c,base,KEYS[1:],z['global_rgb']):
        out[k+'_pca'],ctx=encode(a,c,new,shape)
        out[k]=mapping(net,device,x,info,ctx,shape,a)
        background(k,new)
        if k=='both':out['trained']=mapping(load(HERE/'second',device),device,x,info,ctx,shape,a)
    stats={}
    for k,t in cfg['cuts'].items():
        stats[k]={}
        for mode,cut in [('fixed',.7),('tuned',t)]:
            prefix=k+'_'+mode
            mask=out[prefix+'_mask']=np.zeros_like(f)
            mask[f]=out[k]>cut
            stats[k][mode]=dict(area=int(mask.sum()),fraction=float(mask[f].mean()),threshold=cut)
            Image.fromarray(np.uint8(mask)*255).save(dest/(prefix+'_mask.png'))
            rgb=a['normalized'].copy()
            rgb[~f]=0
            rgb[mask]=.35*rgb[mask]+.65*np.array([0,238,245])
            Image.fromarray(np.uint8(rgb)).save(dest/(prefix+'_overlay.png'))
    np.savez_compressed(dest/'outputs.npz',**out)
    save(dest/'summary.json',dict(source=sha(path),selection=sha(HERE/'results/selection.json'),device=device,centers=a['centers'].tolist(),
         review=a['center_review_reasons'],stats=stats,archive=sha(dest/'outputs.npz')))
    print('Saved',dest,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--image',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    run(args.image,args.output,args.device)
