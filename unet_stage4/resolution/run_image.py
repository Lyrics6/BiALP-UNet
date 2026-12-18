"""Prediction from a single original RGB image. No labels or evaluation caches."""
from windows import *
import argparse
import signals as sg

def run(path,dest,device,keys):
    plan()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Choose empty output directory')
    cfg=get(HERE/'results/selection.json')
    assert cfg['protocol']==sha(HERE/'protocol.json') and cfg['scoring']==sha(HERE/'metrics41.py')
    torch.set_num_threads(1)
    assert sg.bridge.verify_model()=='detail'
    sg.init()
    stage=sg.bridge.Upstream(device=device)
    a=stage.run(path)
    del stage
    f=a['fov']
    c=sg.bridge.aligned_quality(a,a['center_decision'],sg.bridge.REF)
    with Image.open(path) as im:
        shape=im.size
        rgb=np.asarray(im.convert('RGB'))
    _,ctx=sg.make(a,c,shape,dark=False)
    dest.mkdir(exist_ok=True,parents=True)
    out=dict(fov=f,centers=a['centers'],matrix=a['matrix'])
    stats={}
    for side in SIDES:
        active=[key for key in keys if int(key[:-1])==side]
        if not active:continue
        x,info=pack(rgb,ctx,side)
        net=network(side,device)
        for key in active:
            raw=(images_to_scores if key.endswith('F') else sliding)(net,x,device)
            score=out[key]=map_to_field(raw,info,shape,a['matrix'],f)
            m=out[key+'_mask']=np.zeros_like(f,bool)
            m[f]=score>cfg['cut'][key]
            stats[key]=dict(pixels=int(m.sum()),area_fraction=float(m[f].mean()),cut=cfg['cut'][key],model=sha(weights(side)/'net.pt'))
            Image.fromarray(np.uint8(m)*255).save(dest/(key+'_mask.png'))
            image=a['normalized'].copy()
            image[~f]=0
            image[m]=.35*image[m]+.65*np.array([0,236,240])
            Image.fromarray(np.uint8(image)).save(dest/(key+'_overlay.png'))
        del net,x
    np.savez_compressed(dest/'outputs.npz',**out)
    save(dest/'summary.json',dict(source=sha(path),selection=sha(HERE/'results/selection.json'),device=device,centers=a['centers'].tolist(),
        review=a['center_review_reasons'],variants=stats,archive=sha(dest/'outputs.npz')))
    print('Saved',dest,stats.keys())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--image',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--variants',choices=KEYS,nargs='+',default=KEYS)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    opt=p.parse_args()
    run(opt.image,opt.output,opt.device,opt.variants)
