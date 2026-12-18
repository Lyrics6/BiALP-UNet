"""Unannotated inference. Both new U-Nets use the original mapping and TTA."""
from learn import *
import infer as old

def load(name,device):
    p=ROOT/name
    meta=get(p/'complete.json')
    assert meta['recipe']==sha(p/'recipe.json') and meta['model']==sha(p/'net.pt')
    cfg=get(p/'recipe.json')
    assert cfg['experiment']==sha(ROOT/'learn.py')
    for k,v in cfg['code'].items():assert sha(H/k)==v
    net=architecture(name)
    net.load_state_dict(torch.load(p/'net.pt',map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last).eval()

def score(net,path,device,a,extra=None):
    with Image.open(path) as im:
        x,info=features(np.array(im.convert('RGB')))
        shape=im.size
    if extra is not None:x=np.concatenate([x,extra],2)
    values=images_to_scores(net,x,device)
    v=map_to_field(values,info,shape,a['matrix'],a['fov'])
    assert np.isfinite(v).all() and 0<=v.min()<=v.max()<=1
    return v

def batch(name):
    torch.set_num_threads(2)
    device='cuda'
    net=load(name,device)
    start=time.monotonic()
    for i,r in enumerate(old.cohorts(),1):
        rid=r['image_id']
        folder=ROOT/'maps'/rid
        folder.mkdir(exist_ok=True,parents=True)
        out,meta=folder/(name+'.npy'),folder/(name+'.json')
        dest=ROOT/'context'/rid
        ref=H/'inference'/rid/'reference.npz'
        sig=dict(image=r['sha256'],weights=sha(ROOT/name/'net.pt'),ref=sha(ref),code=sha(__file__))
        if name=='guided':sig['extra']=get(dest/'stamp.json')['archive']
        if meta.exists():
            assert get(meta)==dict(sig=sig,value=sha(out))
            continue
        assert sha(r['image_path'])==sig['image']
        extra=None
        if name=='guided':
            assert sha(dest/'guided.npy')==sig['extra']
            extra=np.load(dest/'guided.npy')
        with np.load(ref) as a:v=score(net,r['image_path'],device,a,extra)
        np.save(out,v)
        save(meta,dict(sig=sig,value=sha(out)))
        if i==1 or i%40==0:print(name,i,round(time.monotonic()-start,1),flush=True)
    print('Finished',i)
if __name__=='__main__':batch(sys.argv[1])
