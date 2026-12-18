"""Freeze evaluation rules and cache predictions without reading evaluation masks."""
from network import *
import pca_bridge as bridge
from collections import Counter
NAME=['fit80','fit_all']
CACHE=H/'inference'
QGRID=[round(x*.025,3) for x in range(2,39)]
MIX=[.10,.25,.40]
def verified_net(key,device):
    folder=H/'models'/key
    meta=get(folder/'complete.json')
    assert sha(folder/'net.pt')==meta['model'] and sha(folder/'recipe.json')==meta['recipe']
    for p,s in get(folder/'recipe.json')['code'].items():assert sha(H/p)==s
    return load_net(folder/'net.pt',device)
def trial_design():
    assert bridge.verify_model()=='detail'
    lock(H/'design.json',dict(inputs=sha(H/'download.json'),prior=sha(DD/'protocol.json'),pca=sha(H.parent/'adaptive_pca_3/model/selection.json'),
        files={p:sha(H/p) for p in ['infer.py','data.py','pca_bridge.py','train.py','network.py','evaluate.py']},
        train='Two independent initializations with identical seed, number of updates, architecture and augmentation.',
        rules='Primary: larger training set vs 80 at same number of updates. Additional: exploit continuous PCA using log-odds fusion. Select thresholds by macro Dice on previous 80 only, evaluate previous 40 and new DDR val images separately. Normal check from previous 32.',
        thresholds=QGRID,weights=MIX,empty='Report positive-only macro Dice. Negative or empty transformed masks retained for false-positive counts.'))
def cohorts(allow_partial=False):
    groups=[]
    for r in bridge.cases():
        role=r['role']
        if role not in ['lesion_dev','lesion_confirm','round_holdout']:continue
        groups.append(r)
    if (H/'protocol.json').exists():
        groups+=[r for r in get(H/'protocol.json')['rows'] if r['role']=='fresh']
    elif not allow_partial:raise ValueError('New data protocol unavailable')
    return groups

def frozen_pca(r,params):
    if r['role']=='fresh':
        folder=H/'fresh'/r['image_id']
        cfg=get(folder/'stamp.json')
        assert cfg['input']==r['sha256'] and cfg['archive']==sha(folder/'pca.npz') and cfg['code']==sha(H/'pca_bridge.py')
        with np.load(folder/'pca.npz') as z:return dict(z)
    a=bridge.read(r)
    q,n=params
    f=a['fov']
    pca=bridge.standardized(a['detail'],'detail',bridge.bands(f),f,n)/q['detail']
    return dict(pca=pca,fov=f,matrix=a['matrix'])
def image_prediction(net,path,device,pca):
    with Image.open(path) as f:
        rgb=np.array(f.convert('RGB'))
        shape=f.size
    x,info=features(rgb)
    score=images_to_scores(net,x,device)
    v=map_to_field(score,info,shape,pca['matrix'],pca['fov'])
    assert np.isfinite(v).all() and len(v)>0 and v.min()>=0 and v.max()<=1
    return v
def fusion(v,ratio,w):
    # Combine network odds with relative PCA evidence. Both maps are image-only.
    v=np.clip(v,.00001,.99999)
    odds=np.log(v/(1-v))
    support=np.log(np.clip(ratio,.08,5.))*2
    return 1/(1+np.exp(-((1-w)*odds+w*support)))

def infer_batch(key,items):
    net=verified_net(key,'cuda')
    params=bridge.settings()
    start=time.monotonic()
    for i,r in enumerate(items,1):
        dest=CACHE/r['image_id']
        path=dest/(key+'.npy')
        stamp=dest/(key+'.json')
        sig=dict(source=r['sha256'],model=sha(H/'models'/key/'complete.json'),design=sha(H/'design.json'))
        if stamp.exists():
            cfg=get(stamp)
            assert cfg['identity']==sig and cfg['score']==sha(path)
            continue
        assert sha(r['image_path'])==r['sha256']
        pca=frozen_pca(r,params)
        dest.mkdir(exist_ok=True,parents=True)
        if not (dest/'reference.npz').exists():
            np.savez_compressed(dest/'reference.npz',**pca)
        else:
            with np.load(dest/'reference.npz') as z:
                for k in ['fov','matrix','pca']:assert np.array_equal(z[k],pca[k])
        val=image_prediction(net,r['image_path'],'cuda',pca)
        np.save(path,val)
        save(stamp,dict(identity=sig,score=sha(path),reference=sha(dest/'reference.npz')))
        if i==1 or i%40==0:print(key,i,round(time.monotonic()-start,1))
    print('Finished',key,len(items))
if __name__=='__main__':
    trial_design()
    torch.set_num_threads(2)
    deadline=time.monotonic()+1500
    for key in NAME:
        while not (H/'models'/key/'complete.json').exists():
            if time.monotonic()>deadline:raise TimeoutError(key)
            time.sleep(3)
        infer_batch(key,cohorts(True))
    if not (H/'protocol.json').exists():raise FileNotFoundError('Missing audit')
    for key in NAME:infer_batch(key,cohorts())
