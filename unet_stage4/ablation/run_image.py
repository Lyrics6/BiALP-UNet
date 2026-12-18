"""Image-only replay of all eight variants, independent of stored evaluation predictions."""
from factorial import *
import signals as sg, maps, argparse, agreement, single_pca

def run(path,dest,device):
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Select an empty output folder')
    cfg=config()
    torch.set_num_threads(1)
    assert sg.bridge.verify_model()=='detail'
    sg.init()
    a=sg.bridge.Upstream(device=device).run(path)
    f=a['fov']
    c=sg.bridge.aligned_quality(a,a['center_decision'],sg.bridge.REF)
    with Image.open(path) as im:s,extra=sg.make(a,c,im.size)
    a['pca']=s['base']
    a['dark']=np.sqrt(np.minimum(1.3,s['dark'])*np.minimum(s['base'],1.))
    a['fit_all']=old.image_prediction(old.verified_net('fit_all',device),path,device,a)
    for k in ['specialist','guided']:
        a[k]=maps.score(maps.load(k,device),path,device,a,extra if k=='guided' else None)
    masks=choices(a,cfg)
    rule=get(agreement.OUT/'selection.json')
    assert get(agreement.OUT/'design.json')['code']==sha(agreement.__file__)
    additions=agreement.add(a,rule)
    masks.update(single_pca.additional(a,masks,additions,cfg))
    for k in ['base','C']:masks[k+'_limited']=masks[k]|additions
    dest.mkdir(exist_ok=True,parents=True)
    out=dict(fov=f,centers=a['centers'],matrix=a['matrix'])
    for k in ['pca','dark','fit_all','specialist','guided']:out[k]=a[k]
    stats={}
    for k in masks:
        m=out[k+'_mask']=np.zeros_like(f,bool)
        m[f]=masks[k]
        stats[k]=dict(area=int(m.sum()),fraction=float(masks[k].mean()))
        Image.fromarray(np.uint8(m)*255).save(dest/(k+'_mask.png'))
        img=a['normalized'].copy()
        img[~f]=0
        img[m]=.35*img[m]+.65*np.array([0,235,240])
        Image.fromarray(np.uint8(img)).save(dest/(k+'_overlay.png'))
    np.savez_compressed(dest/'outputs.npz',**out)
    save(dest/'summary.json',dict(source=sha(path),selection=sha(ROOT/'selection.json'),centers=a['centers'].tolist(),
         review=a['center_review_reasons'],device=device,counts=stats,agreement=sha(agreement.OUT/'selection.json'),archive=sha(dest/'outputs.npz')))
    print('Saved',dest,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    opt=parser.parse_args()
    run(opt.image,opt.output,opt.device)
