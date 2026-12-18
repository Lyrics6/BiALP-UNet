"""Image-only stage-four runtime. No evaluation annotations or cached predictions required."""
from infer import *
import argparse

def config():
    cfg=get(H/'selection.json')
    assert sha(H/'design.json')==cfg['design']
    for p,h in get(H/'design.json')['files'].items():
        if sha(H/p)!=h:raise ValueError('Dependency changed '+p)
    assert bridge.verify_model()=='detail'
    return cfg

def run(path,dest,device):
    cfg=config()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Use an empty output directory')
    torch.set_num_threads(1)
    bridge.threadpool_limits(1)
    upstream=bridge.Upstream(device=device)
    a=upstream.run(path)
    f=a['fov']
    pca=bridge.AdaptivePCA()
    c=bridge.aligned_quality(a,a['center_decision'],bridge.REF)
    z=pca.predict(a,c)
    score=bridge.score_output(z,f,*bridge.settings())['detail'][f]
    values=dict(pca=score)
    for name in NAME:
        assert cfg['models'][name]==sha(H/'models'/name/'net.pt')
        values[name]=image_prediction(verified_net(name,device),path,device,a)
    values['fusion']=fusion(values['fit_all'],score,cfg['weight'])
    dest.mkdir(parents=True,exist_ok=True)
    def save_image(name,img):
        x=np.uint8(np.clip(np.rint(img),0,255))
        x[~f]=0
        Image.fromarray(x).save(dest/(name+'.png'))
    out=dict(fov=f,centers=a['centers'],matrix=a['matrix'])
    save_image('normalized',a['normalized'])
    save_image('background',z['background'])
    count={}
    for key,v in values.items():
        threshold=cfg['cutoffs'][key]
        s=np.zeros(f.shape,'f')
        s[f]=v
        mask=s>threshold
        out[key]=s
        out[key+'_mask']=mask
        count[key]=dict(pixels=int(mask.sum()),fraction=float(mask[f].mean()))
        save_image(key+'_mask',mask*255)
        heat=cv2.applyColorMap(np.uint8(np.clip(127.5*s/threshold,0,255)),cv2.COLORMAP_INFERNO)[:,:,::-1]
        save_image(key+'_heat',heat)
        overlay=a['normalized'].copy()
        overlay[mask]=np.uint8(.35*overlay[mask]+.65*np.array([0,242,250]))
        save_image(key+'_overlay',overlay)
    np.savez_compressed(dest/'outputs.npz',**out)
    save(dest/'summary.json',dict(source=sha(path),archive=sha(dest/'outputs.npz'),selection=sha(H/'selection.json'),
        base=a['basic_version'],device=device,centers=a['centers'].tolist(),review=a['center_review_reasons'],
        threshold=cfg['cutoffs'],pca_weight=cfg['weight'],stats=count))
    print('Saved',dest,count)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    run(args.image,args.output,args.device)
