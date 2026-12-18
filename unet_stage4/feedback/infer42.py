"""Apply frozen and retrained networks to the same second-pass inputs."""
from feedback42 import *
def mapping(net,device,x,info,extra,shape,a):
    value=images_to_scores(net,np.concatenate([x,extra],2),device)
    f=a['fov']
    s=map_to_field(value,info,shape,a['matrix'],f)
    assert len(s)==f.sum() and np.isfinite(s).all() and s.min()>=0 and s.max()<=1
    return s
def infer(mode):
    torch.set_num_threads(1)
    freeze()
    trained=mode=='trained'
    net=load(HERE/'second' if trained else A)
    items=fx.old.cohorts()
    start=time.monotonic()
    for i,r in enumerate(items,1):
        rid=r['image_id']
        d=HERE/'context'/rid
        while not (d/'stamp.json').exists():
            if time.monotonic()-start>4200:raise TimeoutError(rid)
            time.sleep(2)
        meta=get(d/'stamp.json')
        folder=HERE/'maps'/rid
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/(mode+'.json')
        model=HERE/'second' if trained else A
        identity=dict(weights=sha(model/'guided/net.pt'),context=sha(d/'stamp.json'),design=sha(HERE/'design.json'),code=sha(__file__))
        if path.exists():
            rec=get(path)
            assert rec['identity']==identity
            for k,h in rec['files'].items():assert sha(folder/(k+'.npy'))==h
            continue
        assert sha(r['image_path'])==r['sha256']==meta['identity']['source']
        with Image.open(r['image_path']) as im:
            shape=im.size
            x,info=features(np.array(im.convert('RGB')))
        with np.load(H/'inference'/rid/'reference.npz') as f:a={k:f[k] for k in ('fov','matrix')}
        files={}
        for k in (['trained'] if trained else KEYS[1:]):
            name=('both' if trained else k)+'.npy'
            assert sha(d/name)==meta['files'][name]
            score=mapping(net,'cuda',x,info,np.load(d/name),shape,a)
            np.save(folder/(k+'.npy'),score)
            files[k]=sha(folder/(k+'.npy'))
        save(path,dict(identity=identity,files=files))
        if i==1 or i%20==0:print(mode,i,round(time.monotonic()-start,1),flush=True)
    print(mode,'complete',len(items))
if __name__=='__main__':infer(sys.argv[1])
